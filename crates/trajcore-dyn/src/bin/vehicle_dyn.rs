//! Experiments for the tractor-semitrailer model and controllers.
//!
//! ```text
//! vehicle_dyn validate <dir>   open-loop runs for tools/reference_sim.py
//! vehicle_dyn compare  <dir>   LQR vs MPC on every robustness case
//! ```

#![allow(clippy::many_single_char_names, clippy::similar_names)]

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::Instant;

use serde_json::{Value, json};
use trajcore_dyn::control::Controller;
use trajcore_dyn::integrate::rk4;
use trajcore_dyn::model::{InputVec, NX, StateVec, TractorTrailer, idx};
use trajcore_dyn::scenario::{self, Setup};
use trajcore_dyn::sim::{self, Metrics, Sample};

type Res<T> = Result<T, Box<dyn std::error::Error>>;
/// An open-loop run: name, initial state, input history, step [s], duration [s].
type Run = (&'static str, StateVec, fn(f64) -> InputVec, f64, f64);

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().collect();
    match (args.get(1).map(String::as_str), args.get(2)) {
        (Some("validate"), Some(dir)) => validate(Path::new(dir)),
        (Some("compare"), Some(dir)) => compare(Path::new(dir)),
        _ => {
            eprintln!("usage: vehicle_dyn (validate|compare) <output dir>");
            std::process::exit(2);
        }
    }
}

fn open_loop(
    model: &TractorTrailer,
    x0: StateVec,
    input: fn(f64) -> InputVec,
    h: f64,
    duration: f64,
) -> String {
    // Positive, finite constants from the run table below.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = (duration / h).round() as usize;
    let mut out = String::from("t,x,y,theta1,theta2,v,delta,F,omega,energy\n");
    let mut x = x0;
    for k in 0..=n {
        let t = k as f64 * h;
        let u = input(t);
        let _ = write!(out, "{t:.6}");
        for i in 0..NX {
            let _ = write!(out, ",{:.17e}", x[i]);
        }
        let _ = writeln!(
            out,
            ",{:.17e},{:.17e},{:.17e}",
            u[0],
            u[1],
            model.kinetic_energy(&x)
        );
        x = rk4(|tt, s| model.f(s, &input(tt)), t, &x, h);
    }
    out
}

fn validate(dir: &Path) -> Res<()> {
    fs::create_dir_all(dir)?;
    let model = TractorTrailer::default();
    let runs: [Run; 4] = [
        (
            "driven_h0.01",
            scenario::driven_initial(),
            scenario::driven_input,
            0.01,
            40.0,
        ),
        (
            "driven_h0.02",
            scenario::driven_initial(),
            scenario::driven_input,
            0.02,
            40.0,
        ),
        (
            "passive_h0.01",
            scenario::passive_initial(),
            scenario::passive_input,
            0.01,
            60.0,
        ),
        (
            "passive_h0.02",
            scenario::passive_initial(),
            scenario::passive_input,
            0.02,
            60.0,
        ),
    ];
    for (name, x0, input, h, dur) in runs {
        let t = Instant::now();
        let csv = open_loop(&model, x0, input, h, dur);
        fs::write(dir.join(format!("rust_{name}.csv")), csv)?;
        println!("{name}: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    }
    Ok(())
}

fn metrics_json(m: &Metrics) -> Value {
    json!({
        "rms_position_m": m.rms_position,
        "max_position_m": m.max_position,
        "rms_trailer_axle_m": m.rms_trailer,
        "max_trailer_axle_m": m.max_trailer,
        "max_heading_rad": m.max_heading,
        "rms_speed_mps": m.rms_speed,
        "input_bound_violations": m.input_violations,
        "slew_violations": m.slew_violations,
        "steer_stop_samples": m.steer_stop,
        "max_input_ratio": m.max_input_ratio,
        "median_time_us": m.median_time * 1e6,
        "p99_time_us": m.p99_time * 1e6,
        "max_time_us": m.max_time * 1e6,
        "failures": m.failures,
        "samples": m.samples,
    })
}

fn trace_csv(model: &TractorTrailer, log: &[Sample]) -> String {
    let mut out = String::from(
        "t,x,y,theta1,theta2,v,delta,x_ref,y_ref,theta1_ref,theta2_ref,v_ref,delta_ref,\
         trailer_x,trailer_y,trailer_x_ref,trailer_y_ref,F_cmd,omega_cmd,F,omega,compute_us\n",
    );
    for s in log {
        let p2 = model.trailer_axle(&s.x);
        let p2r = model.trailer_axle(&s.x_ref);
        let _ = write!(out, "{:.3}", s.t);
        for v in s.x.iter().chain(s.x_ref.iter()) {
            let _ = write!(out, ",{v:.6}");
        }
        let _ = writeln!(
            out,
            ",{:.6},{:.6},{:.6},{:.6},{:.3},{:.6},{:.3},{:.6},{:.2}",
            p2.x,
            p2.y,
            p2r.x,
            p2r.y,
            s.u_cmd[idx::F],
            s.u_cmd[idx::OMEGA],
            s.u_applied[idx::F],
            s.u_applied[idx::OMEGA],
            s.compute_time * 1e6
        );
    }
    out
}

fn slug(name: &str) -> String {
    name.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .take(4)
        .collect::<Vec<_>>()
        .join("_")
        .to_lowercase()
}

// A linear script: reference statistics, then every case for both controllers.
#[allow(clippy::too_many_lines)]
fn compare(dir: &Path) -> Res<()> {
    fs::create_dir_all(dir.join("traces"))?;
    let t_setup = Instant::now();
    let setup = Setup::new();
    let setup_time = t_setup.elapsed().as_secs_f64();
    let r = &setup.reference;

    // Reference statistics.
    let mut ref_csv = String::from("t,x,y,theta1,theta2,v,delta,F,omega,trailer_x,trailer_y\n");
    let (mut max_delta, mut max_omega, mut max_f, mut max_phi) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut min_v, mut max_v, mut max_acc, mut max_lat) =
        (f64::INFINITY, 0.0_f64, 0.0_f64, 0.0_f64);
    for k in 0..r.len() {
        let (x, u) = (r.x[k], r.u[k]);
        let fp = trajcore_dyn::reference::flat_point(&setup.path, setup.model.params.l1, r.t[k]);
        min_v = min_v.min(x[idx::V]);
        max_v = max_v.max(x[idx::V]);
        max_acc = max_acc.max(fp.vdot.abs());
        // Lateral acceleration of the tractor rear axle, v * theta1' = v^2 k1.
        max_lat = max_lat
            .max((x[idx::V] * x[idx::V] * x[idx::DELTA].tan() / setup.model.params.l1).abs());
        let p2 = setup.model.trailer_axle(&x);
        let _ = write!(ref_csv, "{:.3}", r.t[k]);
        for v in x.iter().chain(u.iter()) {
            let _ = write!(ref_csv, ",{v:.6}");
        }
        let _ = writeln!(ref_csv, ",{:.6},{:.6}", p2.x, p2.y);
        max_delta = max_delta.max(x[idx::DELTA].abs());
        max_omega = max_omega.max(u[idx::OMEGA].abs());
        max_f = max_f.max(u[idx::F].abs());
        max_phi = max_phi.max((x[idx::THETA1] - x[idx::THETA2]).abs());
    }
    fs::write(dir.join("reference.csv"), ref_csv)?;
    let defect = setup.lin.iter().map(|l| l.c.norm()).fold(0.0, f64::max);

    // Offline cost of the LQR schedule alone.
    let t_lqr = Instant::now();
    let _ = trajcore_dyn::lqr::GainScheduledLqr::new(r, &setup.lin, &setup.weights)?;
    let lqr_schedule_time = t_lqr.elapsed().as_secs_f64();

    let reference_json = json!({
        "path_duration_s": setup.path.duration(),
        "window_start_s": r.t[0],
        "window_end_s": r.t[r.len() - 1],
        "samples": r.len(),
        "closed_loop_samples": setup.steps,
        "min_speed_mps": min_v,
        "max_speed_mps": max_v,
        "max_abs_tangential_accel_mps2": max_acc,
        "max_abs_lateral_accel_mps2": max_lat,
        "max_abs_delta_rad": max_delta,
        "max_abs_omega_radps": max_omega,
        "max_abs_force_n": max_f,
        "max_abs_articulation_rad": max_phi,
        "max_one_step_defect": defect,
        "setup_time_s": setup_time,
        "lqr_schedule_time_s": lqr_schedule_time,
        "lqr_max_dare_residual": setup.lqr.max_residual,
        "lqr_max_closed_loop_spectral_radius": setup.lqr.max_spectral_radius,
        "limits": {
            "f_max_n": setup.limits.f_max,
            "omega_max_radps": setup.limits.omega_max,
            "delta_max_rad": setup.limits.delta_max,
            "f_rate_max_nps": setup.limits.f_rate_max,
        },
        "dt_s": scenario::DT,
        "substeps": scenario::SUBSTEPS,
        "horizon": scenario::HORIZON,
    });
    println!("{}", serde_json::to_string_pretty(&reference_json)?);

    let mut cases = Vec::new();
    let mut table = String::from(
        "| case | controller | RMS pos [m] | max pos [m] | RMS trailer [m] | max trailer [m] | \
         input viol. | slew viol. | steer stop | median [us] | p99 [us] | failures |\n\
         |---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
    );
    for (case_index, (name, plant)) in scenario::cases().into_iter().enumerate() {
        let mut lqr = setup.lqr.clone();
        let mut mpc = setup.mpc();
        let mut entry = json!({ "case": name });
        let ctrls: [&mut dyn Controller; 2] = [&mut lqr, &mut mpc];
        for ctrl in ctrls {
            let cname = ctrl.name();
            let (log, m) = sim::run(
                r,
                &plant,
                ctrl,
                &setup.limits,
                setup.steps,
                scenario::SUBSTEPS,
            );
            let _ = writeln!(
                table,
                "| {name} | {cname} | {:.3} | {:.3} | {:.3} | {:.3} | {} | {} | {} | {:.2} | {:.2} | {} |",
                m.rms_position,
                m.max_position,
                m.rms_trailer,
                m.max_trailer,
                m.input_violations,
                m.slew_violations,
                m.steer_stop,
                m.median_time * 1e6,
                m.p99_time * 1e6,
                m.failures
            );
            entry[cname.to_lowercase()] = metrics_json(&m);
            fs::write(
                dir.join("traces").join(format!(
                    "{case_index}_{}_{}.csv",
                    slug(name),
                    cname.to_lowercase()
                )),
                trace_csv(&TractorTrailer::new(plant.params), &log),
            )?;
        }
        cases.push(entry);
    }
    print!("{table}");
    let out = json!({ "reference": reference_json, "cases": cases });
    fs::write(
        dir.join("closed_loop.json"),
        serde_json::to_string_pretty(&out)? + "\n",
    )?;
    fs::write(dir.join("closed_loop_table.md"), table)?;
    Ok(())
}
