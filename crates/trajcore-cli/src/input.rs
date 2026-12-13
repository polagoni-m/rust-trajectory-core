//! Waypoint files: JSON or YAML with the same schema.
//!
//! ```yaml
//! waypoints:            # required, at least two [x, y, z] points [m]
//!   - [0.0, 0.0, 1.0]
//!   - [2.0, 0.0, 1.0]
//! limits:               # optional, used for time allocation and rescaling
//!   max_velocity: 2.0
//!   max_acceleration: 2.0
//!   limit_utilisation: 0.95
//! durations: [1.5]      # optional, fixed segment durations (skips allocation)
//! order: 4              # optional, minimised derivative (4 = snap, 3 = jerk)
//! ```

use std::path::Path;

use nalgebra::Vector3;
use serde::{Deserialize, Serialize};

use crate::CliError;

/// Input file format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Format {
    /// JSON.
    Json,
    /// YAML.
    Yaml,
}

impl Format {
    /// Guesses the format from the file extension.
    ///
    /// # Errors
    /// [`CliError::UnknownFormat`] for anything but `.json`, `.yaml`, `.yml`.
    pub fn from_path(path: &Path) -> Result<Self, CliError> {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("json") => Ok(Self::Json),
            Some("yaml" | "yml") => Ok(Self::Yaml),
            _ => Err(CliError::UnknownFormat(path.to_path_buf())),
        }
    }
}

/// Limits as written in a waypoint file.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LimitsSpec {
    /// [m/s]
    pub max_velocity: f64,
    /// [m/s^2]
    pub max_acceleration: f64,
    /// Fraction of the limits targeted, `(0, 1]`.
    #[serde(default = "default_utilisation")]
    pub limit_utilisation: f64,
}

fn default_utilisation() -> f64 {
    trajcore::Limits::default().limit_utilisation
}

impl From<LimitsSpec> for trajcore::Limits {
    fn from(l: LimitsSpec) -> Self {
        Self {
            max_velocity: l.max_velocity,
            max_acceleration: l.max_acceleration,
            limit_utilisation: l.limit_utilisation,
        }
    }
}

/// Parsed waypoint file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaypointFile {
    /// Waypoints `[x, y, z]` [m].
    pub waypoints: Vec<[f64; 3]>,
    /// Optional limits.
    #[serde(default)]
    pub limits: Option<LimitsSpec>,
    /// Optional fixed durations, one per segment [s].
    #[serde(default)]
    pub durations: Option<Vec<f64>>,
    /// Optional minimised derivative order.
    #[serde(default)]
    pub order: Option<usize>,
}

impl WaypointFile {
    /// Parses `text` in the given format.
    ///
    /// # Errors
    /// [`CliError::Json`] or [`CliError::Yaml`] on malformed input.
    pub fn parse(text: &str, format: Format) -> Result<Self, CliError> {
        match format {
            Format::Json => Ok(serde_json::from_str(text)?),
            Format::Yaml => Ok(serde_yaml_ng::from_str(text)?),
        }
    }

    /// Reads and parses a file; the format comes from `format` or the extension.
    ///
    /// # Errors
    /// I/O, format detection and parse errors.
    pub fn load(path: &Path, format: Option<Format>) -> Result<Self, CliError> {
        let format = match format {
            Some(f) => f,
            None => Format::from_path(path)?,
        };
        let text = std::fs::read_to_string(path).map_err(|source| CliError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::parse(&text, format)
    }

    /// Waypoints as nalgebra vectors.
    #[must_use]
    pub fn points(&self) -> Vec<Vector3<f64>> {
        self.waypoints.iter().map(|p| Vector3::from(*p)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_and_yaml_parse_to_the_same_value() {
        let json = r#"{"waypoints": [[0,0,1],[1,2,3]], "limits": {"max_velocity": 1.0, "max_acceleration": 2.0}}"#;
        let yaml = "waypoints:\n  - [0, 0, 1]\n  - [1, 2, 3]\nlimits:\n  max_velocity: 1.0\n  max_acceleration: 2.0\n";
        let a = WaypointFile::parse(json, Format::Json).unwrap();
        let b = WaypointFile::parse(yaml, Format::Yaml).unwrap();
        assert_eq!(a, b);
        assert!((a.limits.unwrap().limit_utilisation - 0.95).abs() < 1e-15);
        assert_eq!(a.points()[1], Vector3::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let err = WaypointFile::parse(r#"{"waypoints": [], "speed": 3}"#, Format::Json);
        assert!(matches!(err, Err(CliError::Json(_))));
    }

    #[test]
    fn format_from_extension() {
        assert_eq!(Format::from_path(Path::new("a.YML")).unwrap(), Format::Yaml);
        assert_eq!(
            Format::from_path(Path::new("a.json")).unwrap(),
            Format::Json
        );
        assert!(Format::from_path(Path::new("a.txt")).is_err());
    }
}
