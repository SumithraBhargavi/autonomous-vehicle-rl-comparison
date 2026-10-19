import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

def create_system_architecture_diagram(out_path: Path):
    fig, ax = plt.subplots(figsize=(14, 8), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')

    # Background subtle styling
    fig.patch.set_facecolor('#ffffff')

    # Color palette
    c_env = '#e0f2fe'      # light blue
    c_env_b = '#0284c7'    # blue border
    c_obs = '#fef3c7'      # light amber
    c_obs_b = '#d97706'    # amber border
    c_policy = '#f3e8ff'   # light purple
    c_policy_b = '#9333ea' # purple border
    c_sup = '#fee2e2'      # light red/rose
    c_sup_b = '#dc2626'    # red border
    c_act = '#dcfce7'      # light green
    c_act_b = '#16a34a'    # green border

    def draw_box(x, y, w, h, bg, border, title, items, title_color='#111827'):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.15,rounding_size=0.2",
            facecolor=bg, edgecolor=border, linewidth=2.0
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.35, title, ha='center', va='center',
                fontsize=11, fontweight='bold', color=title_color)
        for idx, it in enumerate(items):
            ax.text(x + 0.25, y + h - 0.75 - idx * 0.38, f"• {it}", ha='left', va='center',
                    fontsize=8.5, color='#374151')

    # 1. Environment Box
    draw_box(0.5, 3.8, 3.2, 3.8, c_env, c_env_b, "Urban Environment (urban_v3)", [
        "Connected Multi-Lane Road Graph",
        "Residential 350m Curvature Path",
        "Kinematic Bicycle Dynamics (v, δ)",
        "3 Dynamic Non-Ego Vehicles (IDM)",
        "1 Crossing Pedestrian Agent",
        "1 Roadside Static Hazard Obstacle",
        "Signalized Intersections (R/A/G)"
    ])

    # 2. Perception & Sensor Suite
    draw_box(0.5, 0.4, 3.2, 3.0, c_obs, c_obs_b, "Perception System", [
        "360° 16-Beam Synthetic LiDAR (40m)",
        "Telemetry (Speed v, Steer Angle δ)",
        "Waypoint Guidance (Dist d, Heading θ)",
        "Traffic Signal State & Distance",
        "Fault Injection: Noise (σ=0.15)",
        "Fault Injection: Beam Dropout (p=0.20)"
    ])

    # Arrow from Environment to Perception
    ax.annotate("", xy=(2.1, 3.4), xytext=(2.1, 3.8),
                arrowprops=dict(arrowstyle="->", color=c_env_b, lw=2.5))
    ax.text(2.2, 3.6, "State Feedback", fontsize=8, color='#0284c7', fontweight='bold')

    # 3. Observation Space Vector
    rect_obs = patches.FancyBboxPatch(
        (4.3, 2.6), 1.8, 2.6,
        boxstyle="round,pad=0.15,rounding_size=0.15",
        facecolor='#f8fafc', edgecolor='#64748b', linewidth=1.5
    )
    ax.add_patch(rect_obs)
    ax.text(5.2, 4.8, "Observation s_t", ha='center', va='center', fontsize=10, fontweight='bold', color='#1e293b')
    ax.text(5.2, 4.3, "LiDAR Array\n(16 beams)", ha='center', va='center', fontsize=8, color='#475569')
    ax.text(5.2, 3.6, "Vehicle State\n(v, steer, TTC)", ha='center', va='center', fontsize=8, color='#475569')
    ax.text(5.2, 2.9, "Route Guidance\n(d_goal, heading)", ha='center', va='center', fontsize=8, color='#475569')

    # Arrow from Perception & Env to Observation
    ax.annotate("", xy=(4.3, 3.9), xytext=(3.7, 4.5),
                arrowprops=dict(arrowstyle="->", color='#0284c7', lw=2.0))
    ax.annotate("", xy=(4.3, 2.9), xytext=(3.7, 2.2),
                arrowprops=dict(arrowstyle="->", color='#d97706', lw=2.0))

    # 4. RL Agent / Policy Box
    draw_box(6.7, 3.8, 3.2, 3.8, c_policy, c_policy_b, "Deep RL Policy π_θ", [
        "DQN: Discrete 9-Action Q-Network",
        "PPO: Continuous Actor-Critic",
        "SAC: Maximum Entropy Soft Actor",
        "DDPG: Continuous Deterministic Actor",
        "Trained via Reward-Fixed Urban_v3",
        "Zero Retraining / Weights Frozen",
        "Proposes Nominal Action: u_t^RL"
    ])

    # Arrow from Observation to Policy
    ax.annotate("", xy=(6.7, 5.7), xytext=(6.1, 4.3),
                arrowprops=dict(arrowstyle="->", color='#9333ea', lw=2.5))
    ax.text(6.1, 5.2, "Input s_t", fontsize=8.5, color='#9333ea', fontweight='bold')

    # 5. Dual Operational Modes: RAW vs SUPERVISOR
    # Top Branch: RAW MODE (Direct RL Actuation)
    ax.plot([9.9, 11.2, 11.2], [6.2, 6.2, 4.5], color='#475569', lw=2.0, linestyle='--')
    ax.annotate("", xy=(11.2, 4.5), xytext=(11.2, 4.7),
                arrowprops=dict(arrowstyle="->", color='#475569', lw=2.0))
    ax.text(10.6, 6.4, "RAW MODE: u_t = u_t^RL\n(Zero Safety Shielding)", ha='center', va='bottom',
            fontsize=8, fontweight='bold', color='#475569')

    # Bottom Branch: SUPERVISOR MODE
    draw_box(6.7, 0.4, 3.2, 3.0, c_sup, c_sup_b, "Runtime Safety Supervisor S", [
        "TTC Collision Envelope Shielding",
        "Road Boundary Buffer Enforcement",
        "Traffic Signal Compliance Monitor",
        "Deadlock / Stuck Recovery Heuristic",
        "Filters Proposed Action: u_t^RL",
        "Outputs Verified Action: u_t^safe"
    ])

    # Arrow from Policy to Supervisor
    ax.annotate("", xy=(8.3, 3.4), xytext=(8.3, 3.8),
                arrowprops=dict(arrowstyle="->", color=c_policy_b, lw=2.5))
    ax.text(8.4, 3.6, "Nominal u_t^RL", fontsize=8, color='#9333ea', fontweight='bold')

    # Arrow from Supervisor to Actuation
    ax.annotate("", xy=(10.7, 1.9), xytext=(9.9, 1.9),
                arrowprops=dict(arrowstyle="->", color=c_sup_b, lw=2.5))
    ax.text(10.3, 2.1, "SUPERVISED MODE:\nu_t = u_t^safe", fontsize=8, color='#dc2626', fontweight='bold')

    # 6. Actuation & Vehicle Execution Box
    draw_box(10.7, 1.4, 2.8, 3.1, c_act, c_act_b, "Vehicle Actuation", [
        "Continuous Steering Angle δ",
        "Throttle Acceleration a_t",
        "Braking Deceleration b_t",
        "Emergency Braking Override",
        "Updates Ego Vehicle Kinematics",
        "Advances Simulation Clock Δt"
    ])

    # Arrow from Actuation back to Environment
    ax.annotate("", xy=(3.7, 6.8), xytext=(12.1, 4.5),
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.35",
                                color='#16a34a', lw=2.5))
    ax.text(8.0, 7.6, "Actuator Commands Applied to Vehicle Dynamics", ha='center', va='center',
            fontsize=9.5, fontweight='bold', color='#16a34a')

    # Title header
    ax.text(7.0, 7.85, "Comparative Deep RL Autonomous Vehicle Control Architecture with Runtime Safety Supervision",
            ha='center', va='center', fontsize=13, fontweight='bold', color='#0f172a')

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Generated architecture diagram at {out_path}")

if __name__ == "__main__":
    create_system_architecture_diagram(Path("results/urban_v3/final_raw_vs_supervisor/figures/system_architecture.png"))
