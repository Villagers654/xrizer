use super::*;
use glam::{Affine3A, Mat3, Mat4, Quat, Vec3};
use openxr as xr;

/// A pose flagged valid can still be unusable (zero or non-finite quaternion,
/// e.g. before the runtime has a tracking sample). Handed to an app as valid,
/// it turns into NaN in the app's camera and can stay there for the session.
pub fn is_usable_pose(pose: &xr::Posef) -> bool {
    let o = pose.orientation;
    let p = pose.position;
    let len2 = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    len2.is_finite()
        && (0.5..=1.5).contains(&len2)
        && p.x.is_finite()
        && p.y.is_finite()
        && p.z.is_finite()
}

pub fn space_relation_to_openvr_pose(
    location: xr::SpaceLocation,
    velocity: xr::SpaceVelocity,
) -> TrackedDevicePose_t {
    if !location.location_flags.contains(
        xr::SpaceLocationFlags::POSITION_VALID | xr::SpaceLocationFlags::ORIENTATION_VALID,
    ) || !is_usable_pose(&location.pose)
    {
        return TrackedDevicePose_t {
            bPoseIsValid: false,
            bDeviceIsConnected: false,
            mDeviceToAbsoluteTracking: Default::default(),
            vVelocity: Default::default(),
            vAngularVelocity: Default::default(),
            eTrackingResult: ETrackingResult::Running_OutOfRange,
        };
    }

    let location = HmdMatrix34_t::from(location.pose);
    let linear_velo = velocity
        .velocity_flags
        .contains(xr::SpaceVelocityFlags::LINEAR_VALID)
        .then(|| velocity.linear_velocity.into());
    let angular_velo = velocity
        .velocity_flags
        .contains(xr::SpaceVelocityFlags::ANGULAR_VALID)
        .then(|| velocity.angular_velocity.into());

    TrackedDevicePose_t {
        mDeviceToAbsoluteTracking: location,
        vVelocity: linear_velo.unwrap_or_default(),
        vAngularVelocity: angular_velo.unwrap_or_default(),
        eTrackingResult: ETrackingResult::Running_OK,
        bPoseIsValid: true,
        bDeviceIsConnected: true,
    }
}

impl From<Mat4> for HmdMatrix44_t {
    fn from(value: Mat4) -> Self {
        // OpenVR wants data in row major order, so we transpose it
        Self {
            m: value.transpose().to_cols_array_2d(),
        }
    }
}

impl From<xr::Vector3f> for HmdVector3_t {
    fn from(value: xr::Vector3f) -> Self {
        Self {
            v: [value.x, value.y, value.z],
        }
    }
}

impl From<Vec3> for HmdVector3_t {
    fn from(value: Vec3) -> Self {
        Self {
            v: value.to_array(),
        }
    }
}

impl From<Vec3> for HmdVector4_t {
    fn from(value: Vec3) -> Self {
        let mut v = [0.0; 4];
        v[..3].copy_from_slice(&value.to_array());
        v[3] = 1.0;
        Self { v }
    }
}

impl From<Quat> for HmdQuaternionf_t {
    fn from(value: Quat) -> Self {
        Self {
            x: value.x,
            y: value.y,
            z: value.z,
            w: value.w,
        }
    }
}

// https://github.com/ValveSoftware/openvr/wiki/Matrix-Usage-Example
impl From<xr::Posef> for HmdMatrix34_t {
    fn from(pose: xr::Posef) -> Self {
        // openvr matrices are row major, glam matrices are column major

        let rot = Mat3::from_quat(Quat::from_xyzw(
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ))
        .transpose();

        let gen_array = |translation, rot_axis: Vec3| {
            std::array::from_fn(|i| if i == 3 { translation } else { rot_axis[i] })
        };

        Self {
            m: [
                gen_array(pose.position.x, rot.x_axis),
                gen_array(pose.position.y, rot.y_axis),
                gen_array(pose.position.z, rot.z_axis),
            ],
        }
    }
}

impl From<HmdMatrix34_t> for xr::Posef {
    fn from(mat: HmdMatrix34_t) -> Self {
        let mat = mat.m;
        let pos = xr::Vector3f {
            x: mat[0][3],
            y: mat[1][3],
            z: mat[2][3],
        };
        let rot = Quat::from_mat3(
            &Mat3::from_cols(
                Vec3::from_slice(&mat[0][..3]),
                Vec3::from_slice(&mat[1][..3]),
                Vec3::from_slice(&mat[2][..3]),
            )
            .transpose(),
        );
        xr::Posef {
            position: pos,
            orientation: xr::Quaternionf {
                x: rot.x,
                y: rot.y,
                z: rot.z,
                w: rot.w,
            },
        }
    }
}

impl From<Affine3A> for VRBoneTransform_t {
    fn from(value: Affine3A) -> Self {
        let (_, rot, pos) = value.to_scale_rotation_translation();
        Self {
            position: pos.into(),
            orientation: rot.into(),
        }
    }
}

#[cfg(test)]
mod pose_tests {
    use super::*;

    fn loc(o: xr::Quaternionf, p: xr::Vector3f) -> xr::SpaceLocation {
        xr::SpaceLocation {
            location_flags: xr::SpaceLocationFlags::POSITION_VALID
                | xr::SpaceLocationFlags::ORIENTATION_VALID,
            pose: xr::Posef {
                orientation: o,
                position: p,
            },
        }
    }

    #[test]
    fn unusable_valid_flagged_poses_are_invalid() {
        let zero = xr::Quaternionf {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 0.0,
        };
        let nan = xr::Quaternionf {
            x: f32::NAN,
            y: 0.0,
            z: 0.0,
            w: 1.0,
        };
        let inf_pos = xr::Vector3f {
            x: f32::INFINITY,
            y: 0.0,
            z: 0.0,
        };
        for l in [
            loc(zero, Default::default()),
            loc(nan, Default::default()),
            loc(xr::Quaternionf::IDENTITY, inf_pos),
        ] {
            let p = space_relation_to_openvr_pose(l, Default::default());
            assert!(!p.bPoseIsValid);
        }
        let ok = space_relation_to_openvr_pose(
            loc(
                xr::Quaternionf::IDENTITY,
                xr::Vector3f {
                    x: 0.1,
                    y: 1.6,
                    z: -0.2,
                },
            ),
            Default::default(),
        );
        assert!(ok.bPoseIsValid);
        // slightly denormalized quaternions from runtimes are still fine
        let near = xr::Quaternionf {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 0.98,
        };
        assert!(
            space_relation_to_openvr_pose(loc(near, Default::default()), Default::default())
                .bPoseIsValid
        );
    }
}
