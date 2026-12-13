//! Library half of the `trajcore` command-line tool, so the commands can be
//! tested without spawning a process.
#![forbid(unsafe_code)]

pub mod input;

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use clap::{Args, Parser, Subcommand, ValueEnum};
use thiserror::Error;
use trajcore::profile::{JerkLimitedProfile, Profile1D, TrapezoidalProfile};
use trajcore::tracking::{PurePursuit, PurePursuitConfig, UnicycleState, reference_path, simulate};
use trajcore::{KktSolver, Limits, Planner, PolynomialTrajectory};

use crate::input::{Format, WaypointFile};

/// Errors reported by the command-line tool.
#[derive(Debug, Error)]
pub enum CliError {
    /// Reading or writing a file failed.
    #[error("{path}: {source}")]
    Io {
        /// File involved.
        path: PathBuf,
        /// Underlying error.
        #[source]
        source: io::Error,
    },
    /// Writing to stdout failed.
    #[error("write failed: {0}")]
    Write(#[from] io::Error),
    /// Malformed JSON.
    #[error("invalid JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// Malformed YAML.
    #[error("invalid YAML: {0}")]
    Yaml(#[from] serde_yaml_ng::Error),
    /// The input format could not be inferred.
    #[error("cannot infer the format of {0} (use .json, .yaml/.yml or --format)")]
    UnknownFormat(PathBuf),
    /// Planning or simulation failed.
    #[error(transparent)]
    Trajectory(#[from] trajcore::Error),
    /// A command-line value is invalid.
    #[error("invalid argument: {0}")]
    InvalidArgument(&'static str),
}

/// Minimum-snap trajectories, motion profiles and pure-pursuit tracking.
#[derive(Debug, Parser)]
#[command(name = "trajcore", version)]
pub struct Cli {
    /// Command to run.
    #[command(subcommand)]
    pub command: Command,
}

/// Sub-commands.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Plan a trajectory through waypoints and write it as CSV.
    Plan(PlanArgs),
    /// Write a rest-to-rest 1D profile (trapezoidal or jerk-limited) as CSV.
    Profile(ProfileArgs),
    /// Plan, then simulate a unicycle tracking the x-y path with pure pursuit.
    Track(TrackArgs),
}

/// Solver choice on the command line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SolverArg {
    /// Full-pivot LU (matches the C++ reference).
    Full,
    /// Partial-pivot LU.
    Partial,
}

/// Options shared by `plan` and `track`.
#[derive(Debug, Args)]
pub struct PlanOptions {
    /// Waypoint file (.json, .yaml or .yml).
    #[arg(short, long)]
    pub input: PathBuf,
    /// Force the input format instead of using the extension.
    #[arg(long, value_enum)]
    pub format: Option<Format>,
    /// Minimised derivative order (overrides the file; 4 = snap).
    #[arg(long)]
    pub order: Option<usize>,
    /// Velocity limit [m/s] (overrides the file).
    #[arg(long)]
    pub max_velocity: Option<f64>,
    /// Acceleration limit [m/s^2] (overrides the file).
    #[arg(long)]
    pub max_acceleration: Option<f64>,
    /// Fraction of the limits to use (overrides the file).
    #[arg(long)]
    pub utilisation: Option<f64>,
    /// KKT solver.
    #[arg(long, value_enum, default_value = "full")]
    pub solver: SolverArg,
}

/// `trajcore plan`.
#[derive(Debug, Args)]
pub struct PlanArgs {
    /// Planning options.
    #[command(flatten)]
    pub plan: PlanOptions,
    /// Sample period [s].
    #[arg(long, default_value_t = 0.01)]
    pub dt: f64,
    /// Output CSV (stdout if omitted).
    #[arg(short, long)]
    pub output: Option<PathBuf>,
}

/// `trajcore profile`.
#[derive(Debug, Args)]
pub struct ProfileArgs {
    /// Distance to travel [m].
    #[arg(long)]
    pub distance: f64,
    /// Velocity limit [m/s].
    #[arg(long)]
    pub max_velocity: f64,
    /// Acceleration limit [m/s^2].
    #[arg(long)]
    pub max_acceleration: f64,
    /// Jerk limit [m/s^3]; omit for a trapezoidal profile.
    #[arg(long)]
    pub max_jerk: Option<f64>,
    /// Sample period [s].
    #[arg(long, default_value_t = 0.01)]
    pub dt: f64,
    /// Output CSV (stdout if omitted).
    #[arg(short, long)]
    pub output: Option<PathBuf>,
}

/// `trajcore track`.
#[derive(Debug, Args)]
pub struct TrackArgs {
    /// Planning options.
    #[command(flatten)]
    pub plan: PlanOptions,
    /// Simulation and reference sample period [s].
    #[arg(long, default_value_t = 0.02)]
    pub dt: f64,
    /// Pure-pursuit look-ahead distance [m].
    #[arg(long, default_value_t = 0.4)]
    pub lookahead: f64,
    /// Extra simulated time after the reference ends [s].
    #[arg(long, default_value_t = 2.0)]
    pub settle: f64,
    /// Output CSV (stdout if omitted).
    #[arg(short, long)]
    pub output: Option<PathBuf>,
}

/// Plans the trajectory described by `opts`.
///
/// Fixed durations in the file take precedence over limits; otherwise the
/// limits (file values, overridden by flags, defaulted) drive allocation.
///
/// # Errors
/// File, parse and planning errors.
pub fn plan_from_options(opts: &PlanOptions) -> Result<PolynomialTrajectory, CliError> {
    let file = WaypointFile::load(&opts.input, opts.format)?;
    let waypoints = file.points();
    let solver = match opts.solver {
        SolverArg::Full => KktSolver::FullPivLu,
        SolverArg::Partial => KktSolver::PartialPivLu,
    };
    let planner = Planner::new()
        .order(
            opts.order
                .or(file.order)
                .unwrap_or(trajcore::minsnap::MIN_SNAP),
        )
        .solver(solver);
    if let Some(durations) = &file.durations {
        return Ok(planner.plan_with_durations(&waypoints, durations)?);
    }
    let mut limits: Limits = file.limits.map(Into::into).unwrap_or_default();
    if let Some(v) = opts.max_velocity {
        limits.max_velocity = v;
    }
    if let Some(a) = opts.max_acceleration {
        limits.max_acceleration = a;
    }
    if let Some(u) = opts.utilisation {
        limits.limit_utilisation = u;
    }
    Ok(planner.plan(&waypoints, &limits)?)
}

fn check_dt(dt: f64) -> Result<(), CliError> {
    if dt > 0.0 && dt.is_finite() {
        Ok(())
    } else {
        Err(CliError::InvalidArgument(
            "--dt must be positive and finite",
        ))
    }
}

/// Writes the sampled trajectory as CSV (position through snap).
///
/// # Errors
/// I/O errors.
pub fn write_trajectory_csv<W: Write + ?Sized>(
    traj: &PolynomialTrajectory,
    dt: f64,
    out: &mut W,
) -> io::Result<()> {
    writeln!(out, "t,px,py,pz,vx,vy,vz,ax,ay,az,jx,jy,jz,sx,sy,sz")?;
    for (t, s) in traj.samples(dt) {
        write!(out, "{t:.6}")?;
        for v in [s.position, s.velocity, s.acceleration, s.jerk, s.snap] {
            write!(out, ",{:.9},{:.9},{:.9}", v.x, v.y, v.z)?;
        }
        writeln!(out)?;
    }
    Ok(())
}

fn write_profile_csv<W: Write + ?Sized, P: Profile1D + ?Sized>(
    profile: &P,
    dt: f64,
    out: &mut W,
) -> io::Result<()> {
    writeln!(out, "t,p,v,a,j")?;
    let total = profile.duration();
    let mut k = 0_u32;
    loop {
        let t = (f64::from(k) * dt).min(total);
        let s = profile.state(t);
        writeln!(
            out,
            "{t:.6},{:.9},{:.9},{:.9},{:.9}",
            s.position, s.velocity, s.acceleration, s.jerk
        )?;
        if t >= total {
            return Ok(());
        }
        k += 1;
    }
}

/// Opens `path` for writing, or returns `stdout` when `path` is `None`.
fn with_output<F>(path: Option<&Path>, stdout: &mut dyn Write, f: F) -> Result<(), CliError>
where
    F: FnOnce(&mut dyn Write) -> io::Result<()>,
{
    match path {
        Some(p) => {
            let io_err = |source| CliError::Io {
                path: p.to_path_buf(),
                source,
            };
            let mut w = BufWriter::new(File::create(p).map_err(io_err)?);
            f(&mut w).map_err(io_err)?;
            w.flush().map_err(io_err)
        }
        None => Ok(f(stdout)?),
    }
}

/// Runs one command. Data goes to the output file or `stdout`; a one-line
/// summary goes to `log`.
///
/// # Errors
/// Any [`CliError`].
pub fn run(cli: &Cli, stdout: &mut dyn Write, log: &mut dyn Write) -> Result<(), CliError> {
    match &cli.command {
        Command::Plan(args) => {
            check_dt(args.dt)?;
            let traj = plan_from_options(&args.plan)?;
            with_output(args.output.as_deref(), stdout, |w| {
                write_trajectory_csv(&traj, args.dt, w)
            })?;
            writeln!(
                log,
                "segments={} duration={:.4}s max_speed={:.4} max_accel={:.4}",
                traj.num_segments(),
                traj.duration(),
                traj.max_speed(trajcore::minsnap::PEAK_SAMPLES_PER_SEGMENT),
                traj.max_acceleration(trajcore::minsnap::PEAK_SAMPLES_PER_SEGMENT),
            )?;
        }
        Command::Profile(args) => {
            check_dt(args.dt)?;
            let profile: Box<dyn Profile1D> = match args.max_jerk {
                Some(j) => Box::new(JerkLimitedProfile::new(
                    args.distance,
                    args.max_velocity,
                    args.max_acceleration,
                    j,
                )?),
                None => Box::new(TrapezoidalProfile::new(
                    args.distance,
                    args.max_velocity,
                    args.max_acceleration,
                )?),
            };
            with_output(args.output.as_deref(), stdout, |w| {
                write_profile_csv(profile.as_ref(), args.dt, w)
            })?;
            writeln!(
                log,
                "duration={:.4}s peak_velocity={:.4}",
                profile.duration(),
                profile.peak_velocity()
            )?;
        }
        Command::Track(args) => {
            check_dt(args.dt)?;
            let traj = plan_from_options(&args.plan)?;
            let path = reference_path(&traj, args.dt)?;
            let start = traj.state(0.0);
            let heading = traj.velocity(1e-3 * traj.duration());
            let initial = UnicycleState {
                x: start.position.x,
                y: start.position.y,
                theta: heading.y.atan2(heading.x),
            };
            let config = PurePursuitConfig {
                lookahead: args.lookahead,
                ..PurePursuitConfig::default()
            };
            let mut controller = PurePursuit::new(&path, config)?;
            let log_rows = simulate(
                &mut controller,
                &path,
                initial,
                args.dt,
                traj.duration() + args.settle,
            )?;
            with_output(args.output.as_deref(), stdout, |w| {
                writeln!(w, "t,x,y,theta,v,omega,cross_track_error")?;
                for r in &log_rows {
                    writeln!(
                        w,
                        "{:.6},{:.9},{:.9},{:.9},{:.9},{:.9},{:.9}",
                        r.t,
                        r.state.x,
                        r.state.y,
                        r.state.theta,
                        r.command.v,
                        r.command.omega,
                        r.cross_track_error
                    )?;
                }
                Ok(())
            })?;
            let n = log_rows.len() as f64;
            let max = log_rows
                .iter()
                .map(|r| r.cross_track_error)
                .fold(0.0, f64::max);
            let rms = (log_rows
                .iter()
                .map(|r| r.cross_track_error.powi(2))
                .sum::<f64>()
                / n)
                .sqrt();
            writeln!(
                log,
                "steps={} max_cte={max:.4} rms_cte={rms:.4}",
                log_rows.len()
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let base = std::env::var_os("TEST_TMPDIR").map_or_else(std::env::temp_dir, PathBuf::from);
        base.join(format!("trajcore-cli-{}-{name}", std::process::id()))
    }

    fn run_args(args: &[&str]) -> Result<(String, String), CliError> {
        let cli = Cli::try_parse_from(args).expect("arguments parse");
        let (mut out, mut log) = (Vec::new(), Vec::new());
        run(&cli, &mut out, &mut log)?;
        Ok((
            String::from_utf8(out).unwrap(),
            String::from_utf8(log).unwrap(),
        ))
    }

    #[test]
    fn plan_writes_csv_to_stdout() {
        let input = scratch("wp.yaml");
        std::fs::write(
            &input,
            "waypoints:\n  - [0, 0, 1]\n  - [2, 0, 1]\n  - [2, 2, 1]\ndurations: [2.0, 2.0]\n",
        )
        .unwrap();
        let (out, log) = run_args(&[
            "trajcore",
            "plan",
            "-i",
            input.to_str().unwrap(),
            "--dt",
            "0.5",
        ])
        .unwrap();
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines[0], "t,px,py,pz,vx,vy,vz,ax,ay,az,jx,jy,jz,sx,sy,sz");
        assert_eq!(lines.len(), 1 + 9);
        assert!(lines[9].starts_with("4.000000,2.000000000,2.000000000,1.000000000"));
        assert!(log.starts_with("segments=2 duration=4.0000s"));
        std::fs::remove_file(input).ok();
    }

    #[test]
    fn plan_writes_csv_file_with_limit_overrides() {
        let input = scratch("wp.json");
        let output = scratch("traj.csv");
        std::fs::write(&input, r#"{"waypoints": [[0,0,0],[3,0,0],[3,3,0]]}"#).unwrap();
        run_args(&[
            "trajcore",
            "plan",
            "-i",
            input.to_str().unwrap(),
            "-o",
            output.to_str().unwrap(),
            "--max-velocity",
            "1.0",
            "--solver",
            "partial",
        ])
        .unwrap();
        let csv = std::fs::read_to_string(&output).unwrap();
        let max_speed = csv
            .lines()
            .skip(1)
            .map(|l| {
                let f: Vec<f64> = l.split(',').map(|x| x.parse().unwrap()).collect();
                (f[4] * f[4] + f[5] * f[5] + f[6] * f[6]).sqrt()
            })
            .fold(0.0, f64::max);
        assert!(max_speed <= 0.95 + 2e-3, "{max_speed}");
        std::fs::remove_file(input).ok();
        std::fs::remove_file(output).ok();
    }

    #[test]
    fn profile_and_track_commands_run() {
        let (out, log) = run_args(&[
            "trajcore",
            "profile",
            "--distance",
            "2",
            "--max-velocity",
            "1",
            "--max-acceleration",
            "1",
            "--max-jerk",
            "2",
            "--dt",
            "0.1",
        ])
        .unwrap();
        let last = out.lines().last().unwrap();
        assert!(last.contains(",2.000000000,"), "{last}");
        assert!(log.starts_with("duration="));

        let input = scratch("track.yaml");
        std::fs::write(&input, "waypoints: [[0,0,0],[3,0,0],[4,2,0]]\nlimits: {max_velocity: 1.0, max_acceleration: 1.0}\n").unwrap();
        let (out, log) = run_args(&["trajcore", "track", "-i", input.to_str().unwrap()]).unwrap();
        assert!(out.starts_with("t,x,y,theta,v,omega,cross_track_error"));
        assert!(log.contains("max_cte="));
        std::fs::remove_file(input).ok();
    }

    #[test]
    fn errors_are_reported_not_panicked() {
        let missing = scratch("does-not-exist.json");
        let err = run_args(&["trajcore", "plan", "-i", missing.to_str().unwrap()]).unwrap_err();
        assert!(matches!(err, CliError::Io { .. }));
        let err = run_args(&["trajcore", "plan", "-i", "x.txt"]).unwrap_err();
        assert!(matches!(err, CliError::UnknownFormat(_)));
        let err = run_args(&[
            "trajcore",
            "profile",
            "--distance",
            "1",
            "--max-velocity",
            "1",
            "--max-acceleration",
            "1",
            "--dt",
            "0",
        ])
        .unwrap_err();
        assert!(matches!(err, CliError::InvalidArgument(_)));
        let bad = scratch("one.json");
        std::fs::write(&bad, r#"{"waypoints": [[0,0,0]]}"#).unwrap();
        let err = run_args(&["trajcore", "plan", "-i", bad.to_str().unwrap()]).unwrap_err();
        assert!(matches!(
            err,
            CliError::Trajectory(trajcore::Error::TooFewWaypoints(1))
        ));
        std::fs::remove_file(bad).ok();
    }
}
