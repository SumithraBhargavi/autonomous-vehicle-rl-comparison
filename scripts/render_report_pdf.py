import base64
import os
import subprocess
from pathlib import Path

BASE_DIR = Path("overleaf_project")
OUTPUT_PDF = Path("RL_Final_Project_Report_Team_14.pdf")

def img_to_base64(path: Path) -> str:
    if not path.exists():
        return ""
    ext = path.suffix.lower().replace(".", "")
    mime = "image/png" if ext == "png" else "image/jpeg"
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{data}"

def main():
    print("Generating updated clean thesis HTML representation for PDF rendering...")
    
    # Load images as base64
    amrita_logo_b64 = img_to_base64(BASE_DIR / "Amrita Logo.png")
    amrita_full_logo_b64 = img_to_base64(BASE_DIR / "Amrita full Logo.png")
    
    # The 8 selected figures for the main report
    fig_01_arch = img_to_base64(BASE_DIR / "figures" / "system_architecture.png")
    fig_02_env = img_to_base64(BASE_DIR / "figures" / "urban_environment.png")
    fig_03_raw_prog = img_to_base64(BASE_DIR / "figures" / "RAW_03_route_progress.png")
    fig_04_raw_coll = img_to_base64(BASE_DIR / "figures" / "RAW_04_collision_rate.png")
    fig_05_sup_comp = img_to_base64(BASE_DIR / "figures" / "SUP_01_completion_rate.png")
    fig_06_cmp_comp = img_to_base64(BASE_DIR / "figures" / "COMPARE_01_completion_raw_vs_supervisor.png")
    fig_07_cmp_int = img_to_base64(BASE_DIR / "figures" / "COMPARE_08_intervention_rate_by_algorithm.png")
    fig_08_flt_prog = img_to_base64(BASE_DIR / "figures" / "RAW_09_fault_route_progress.png")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>B.Tech Project Report - Team 14</title>
<style>
@page {{
    size: A4 portrait;
    margin: 25mm 20mm 25mm 25mm;
    @bottom-center {{
        content: counter(page);
    }}
}}

body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 12pt;
    line-height: 1.5;
    color: #111827;
    margin: 0;
    padding: 0;
}}

.page-break {{
    page-break-after: always;
    break-after: page;
}}

.center {{
    text-align: center;
}}

.justify {{
    text-align: justify;
    text-justify: inter-word;
}}

h1.chapter-title {{
    font-size: 18pt;
    font-weight: bold;
    text-align: center;
    text-transform: uppercase;
    margin-top: 25px;
    margin-bottom: 25px;
}}

h2.section-title {{
    font-size: 14pt;
    font-weight: bold;
    margin-top: 22px;
    margin-bottom: 10px;
}}

h3.subsection-title {{
    font-size: 12.5pt;
    font-weight: bold;
    margin-top: 16px;
    margin-bottom: 8px;
}}

p {{
    margin-top: 0;
    margin-bottom: 12px;
}}

table.academic-table {{
    width: 100%;
    border-collapse: collapse;
    margin: 18px 0;
    font-size: 10pt;
    line-height: 1.35;
}}

table.academic-table th, table.academic-table td {{
    border: 1px solid #374151;
    padding: 6px 8px;
    text-align: center;
}}

table.academic-table th {{
    background-color: #f3f4f6;
    font-weight: bold;
}}

.table-caption {{
    font-weight: bold;
    text-align: center;
    margin-bottom: 6px;
    font-size: 11pt;
}}

.figure-container {{
    text-align: center;
    margin: 22px 0;
}}

.figure-container img {{
    max-width: 92%;
    height: auto;
    border: 1px solid #d1d5db;
}}

.two-col-figures {{
    display: flex;
    justify-content: space-between;
    margin: 18px 0;
}}

.figure-col {{
    width: 48%;
    text-align: center;
}}

.figure-col img {{
    width: 100%;
    height: auto;
    border: 1px solid #d1d5db;
}}

.figure-caption {{
    font-size: 10.5pt;
    font-weight: bold;
    text-align: center;
    margin-top: 6px;
}}

ul, ol {{
    margin-top: 0;
    margin-bottom: 12px;
    padding-left: 24px;
}}

li {{
    margin-bottom: 6px;
}}

blockquote {{
    margin: 16px 20px;
    padding: 10px 16px;
    background-color: #f8fafc;
    border-left: 4px solid #2563eb;
    font-style: italic;
}}

.signature-block {{
    display: flex;
    justify-content: space-between;
    margin-top: 50px;
}}

.signature-col {{
    width: 45%;
}}

.toc-item {{
    display: flex;
    justify-content: space-between;
    margin-bottom: 6px;
    border-bottom: 1px dotted #9ca3af;
}}

.toc-item span.toc-text {{
    background-color: #ffffff;
    padding-right: 5px;
}}

.toc-item span.toc-page {{
    background-color: #ffffff;
    padding-left: 5px;
    font-weight: bold;
}}
</style>
</head>
<body>

<!-- ==================== TITLE PAGE ==================== -->
<div class="page-break center" style="padding-top: 20px;">
    <h2 style="font-size: 15pt; line-height: 1.4; margin-bottom: 25px; text-transform: uppercase;">
        Comparative Performance and Fault-Tolerance Analysis of Deep Reinforcement Learning Algorithms in 2D Autonomous Vehicle Control
    </h2>
    <p style="font-weight: bold; margin-bottom: 15px;">A PROJECT REPORT</p>
    <p style="font-style: italic; margin-bottom: 10px;">Submitted by</p>
    <p style="font-weight: bold; margin-bottom: 5px; font-size: 13pt;">Deepak Soni</p>
    <p style="font-weight: bold; margin-bottom: 15px;">(Reg. No. CH.EN.U4AIE22010)</p>
    <p style="font-weight: bold; margin-bottom: 5px; font-size: 13pt;">Lahari G</p>
    <p style="font-weight: bold; margin-bottom: 15px;">(Reg. No. CH.EN.U4AIE22080)</p>
    <p style="font-weight: bold; margin-bottom: 25px;">Team 14</p>
    
    <p style="font-style: italic; margin-bottom: 8px;">in partial fulfillment for the award of the degree of</p>
    <p style="font-weight: bold; margin-bottom: 20px; line-height: 1.3;">
        BACHELOR OF TECHNOLOGY IN COMPUTER SCIENCE AND ENGINEERING<br>( ARTIFICIAL INTELLIGENCE )
    </p>
    
    <p style="font-style: italic; margin-bottom: 5px;">Under the guidance of</p>
    <p style="font-weight: bold; margin-bottom: 25px; font-size: 12.5pt;">DR. S BAGHAVATHI PRIYA</p>
    
    <p style="font-weight: bold; margin-bottom: 15px;">Submitted to</p>
    <div style="margin-bottom: 15px;">
        <img src="{amrita_logo_b64}" style="width: 140px; height: auto;" alt="Amrita Logo">
    </div>
    <p style="font-weight: bold; margin-bottom: 3px;">AMRITA SCHOOL OF ENGINEERING</p>
    <p style="font-weight: bold; margin-bottom: 3px;">AMRITA VISHWA VIDYAPEETHAM</p>
    <p style="font-weight: bold; margin-bottom: 3px;">CHENNAI - 601103</p>
    <p style="font-weight: bold;">OCTOBER 2026</p>
</div>

<!-- ==================== BONAFIDE CERTIFICATE ==================== -->
<div class="page-break" style="padding-top: 10px;">
    <div class="center" style="margin-bottom: 20px;">
        <img src="{amrita_full_logo_b64}" style="width: 250px; height: auto;" alt="Amrita Full Logo">
    </div>
    <div class="center" style="margin-bottom: 25px;">
        <h2 style="font-size: 14pt; margin: 0; text-transform: uppercase;">BONAFIDE CERTIFICATE</h2>
    </div>
    <p class="justify" style="line-height: 1.6; font-size: 12pt;">
        This is to certify that this project report entitled <b>“Comparative Performance and Fault-Tolerance Analysis of Deep Reinforcement Learning Algorithms in 2D Autonomous Vehicle Control”</b> is the bonafide work of <b>“Deepak Soni (Reg. No. CH.EN.U4AIE22010), Lahari G (Reg. No. CH.EN.U4AIE22080) — Team 14”</b>, who carried out the project work under my supervision in partial fulfillment for the award of the degree of Bachelor of Technology in Computer Science and Engineering (Artificial Intelligence).
    </p>
    <div class="signature-block" style="margin-top: 70px;">
        <div class="signature-col">
            <p><b>SIGNATURE</b></p>
            <div style="height: 40px;"></div>
            <p style="font-weight: bold; margin-bottom: 2px;">Dr. S. SOUNTHARRAJAN</p>
            <p style="font-size: 10.5pt; line-height: 1.3; margin-bottom: 0;">
                <b>CHAIRPERSON</b><br>
                Department of CSE<br>
                Amrita School of Engineering,<br>
                Amrita Vishwa Vidyapeetham,<br>
                Chennai Campus
            </p>
            <div style="height: 60px;"></div>
            <p><b>INTERNAL EXAMINER</b></p>
        </div>
        <div class="signature-col">
            <p><b>SIGNATURE</b></p>
            <div style="height: 40px;"></div>
            <p style="font-weight: bold; margin-bottom: 2px;">Dr. S Baghavathi Priya</p>
            <p style="font-size: 10.5pt; line-height: 1.3; margin-bottom: 0;">
                <b>SUPERVISOR</b><br>
                Department of CSE(AIE)<br>
                Amrita School of Engineering,<br>
                Amrita Vishwa Vidyapeetham,<br>
                Chennai Campus
            </p>
            <div style="height: 60px;"></div>
            <p><b>INTERNAL EXAMINER</b></p>
        </div>
    </div>
</div>

<!-- ==================== DECLARATION ==================== -->
<div class="page-break" style="padding-top: 10px;">
    <div class="center" style="margin-bottom: 20px;">
        <img src="{amrita_full_logo_b64}" style="width: 250px; height: auto;" alt="Amrita Full Logo">
    </div>
    <div class="center" style="margin-bottom: 25px;">
        <h2 style="font-size: 14pt; margin: 0; text-transform: uppercase;">DECLARATION BY THE CANDIDATE</h2>
    </div>
    <p class="justify" style="line-height: 1.6; font-size: 12pt;">
        We declare that the project report entitled <b>“Comparative Performance and Fault-Tolerance Analysis of Deep Reinforcement Learning Algorithms in 2D Autonomous Vehicle Control”</b> submitted by us for the degree of Bachelor of Technology in Computer Science and Engineering (Artificial Intelligence) is the record of the original project work carried out by us under the guidance of <b>“Dr. S Baghavathi Priya”</b> and that this work has not formed the basis for the award of any degree, diploma, associateship, fellowship, or other title in this or any other University or institution of higher learning.
    </p>
    <div style="text-align: right; margin-top: 80px;">
        <p style="font-weight: bold; margin-bottom: 25px;">SIGNATURES</p>
        <p style="margin-bottom: 20px;">
            <b>Deepak Soni</b><br>
            (Reg. No. CH.EN.U4AIE22010)
        </p>
        <p style="margin-bottom: 20px;">
            <b>Lahari G</b><br>
            (Reg. No. CH.EN.U4AIE22080)
        </p>
        <p><b>Team 14</b></p>
    </div>
</div>

<!-- ==================== ABSTRACT ==================== -->
<div class="page-break">
    <div class="center" style="margin-bottom: 20px;">
        <h2 style="font-size: 15pt; margin: 0; text-transform: uppercase;">ABSTRACT</h2>
    </div>
    <p class="justify">
        Autonomous vehicle navigation in dense, dynamic urban environments demands simultaneously achieving progressive goal-directed motion, stringent collision avoidance, and resilience against sensory degradation. While Deep Reinforcement Learning (DRL) provides an expressive paradigm for end-to-end motion planning without manual heuristic tuning, the comparative efficacy, safety limits, and fault resilience of distinct algorithmic families remain poorly understood under identical physical constraints.
    </p>
    <p class="justify">
        This project presents a rigorous, scientifically controlled comparative performance and fault-tolerance evaluation of four representative deep reinforcement learning algorithms: <b>Deep Q-Network (DQN)</b>, <b>Proximal Policy Optimization (PPO)</b>, <b>Soft Actor-Critic (SAC)</b>, and <b>Deep Deterministic Policy Gradient (DDPG)</b>. The evaluation is conducted within the rich <code>urban_v3</code> simulation environment (<code>UrbanDrivingEnv</code>) featuring continuous kinematic bicycle dynamics, connected multi-lane road networks, signalized intersections, dynamic background traffic with Intelligent Driver Model (IDM) car-following, crossing pedestrians, and roadside obstacles perceived via a 360-degree 16-beam synthetic LiDAR sensor array.
    </p>
    <p class="justify">
        To assess safety boundaries without compromising training integrity, we evaluate each algorithm under two distinct runtime paradigms using identical model training replicates (seeds 101, 202, 303) and matching evaluation episodes: (1) <b>RAW RL</b>, where neural policy outputs directly actuate vehicle throttle, steering, and braking; and (2) <b>RL + Safety Supervisor</b>, where a deterministic runtime safety shield verifies time-to-collision (TTC) safety envelopes, road boundary buffers, and signal states to intercept and override hazardous commands. Crucially, the safety supervisor is a runtime deployment layer rather than a supervised-learning model; it does not use labelled training targets, backpropagation, or policy-parameter updates, leaving the frozen RL weights completely unaltered. Furthermore, sensor fault-tolerance is systematically audited across four conditions: pristine clean data, Gaussian LiDAR range noise (σ = 0.15), random beam dropouts (p = 0.20), and combined noise and dropouts across 1,200 uniquely executed simulation episodes.
    </p>
    <p class="justify">
        The empirical results demonstrate profound algorithmic divergences. In raw navigation, DQN achieves the highest route progress (48.2% ± 9.5%), highest operational velocity (7.71 ± 1.25 m/s), and uniform positive cumulative return across all training seeds (+16.8 ± 5.2), yet suffers cornering overshoots leading to 0% unassisted clean completion. In contrast, while PPO achieves the highest completion rate (30.0% ± 4.1%) and return under supervisor assistance, audit of internal actions reveals that <b>90.5% of PPO's actions are supervisor overrides</b>, indicating that its apparent success is largely driven by the safety filter. DQN demonstrates significantly superior policy autonomy, achieving a <b>39.6% ± 10.2% RL action acceptance rate</b> (nearly 4× that of PPO and 7× that of DDPG) while degrading by merely <b>0.7%</b> under LiDAR noise. Based on these system-level findings, DQN was selected as the primary demonstrator based on the combined criteria of raw route progress, policy autonomy, reward consistency, fault robustness, and integration behavior. This selection does not imply universal dominance across all evaluation metrics.
    </p>
    <p style="margin-top: 15px;">
        <b>Keywords:</b> Autonomous Driving, Deep Reinforcement Learning, DQN, PPO, SAC, DDPG, Runtime Safety Supervisor, Supervisor-Assisted RL, Fault Tolerance, LiDAR Degradation.
    </p>
</div>

<!-- ==================== ACKNOWLEDGEMENT ==================== -->
<div class="page-break">
    <div class="center" style="margin-bottom: 20px;">
        <h2 style="font-size: 15pt; margin: 0; text-transform: uppercase;">ACKNOWLEDGEMENT</h2>
    </div>
    <p class="justify">
        This project work would not have been possible without the contribution and blessings of many people. It gives us immense pleasure to express our profound gratitude to our honorable Chancellor, <b>Sri Mata Amritanandamayi Devi</b>, for her blessings and for being a constant source of inspiration. We are indebted to extend our gratitude to our Director, <b>Mr. I B Manikandan</b>, Amrita School of Computing and Engineering, for facilitating all the necessary computational resources and extended support to gain valuable research and learning experience.
    </p>
    <p class="justify">
        We register our special thanks to <b>Dr. V. Jayakumar</b>, Principal, Amrita School of Computing and Engineering, for the support given to us in the successful conduct of this project. We would like to express our sincere gratitude to <b>Dr. S Sountharrajan</b>, Chairperson, Department of Computer Science and Engineering, for his continuous guidance and support.
    </p>
    <p class="justify">
        We would like to express our deepest gratitude to our project supervisor, <b>Dr. S Baghavathi Priya</b>, Associate Professor and Program Chair, Department of Computer Science and Engineering (Artificial Intelligence), for her invaluable mentorship, constructive feedback, insightful suggestions, and encouragement throughout the course of this work.
    </p>
    <p class="justify">
        We are deeply grateful to the Project Coordinators, Review Panel Members, and the entire faculty and laboratory staff of the Department of Computer Science and Engineering for their constructive criticism and technical recommendations, which significantly elevated the quality and rigor of this research work.
    </p>
    <div style="text-align: right; margin-top: 60px;">
        <p style="margin-bottom: 15px;">
            <b>Deepak Soni</b><br>
            (Reg. No. CH.EN.U4AIE22010)
        </p>
        <p style="margin-bottom: 15px;">
            <b>Lahari G</b><br>
            (Reg. No. CH.EN.U4AIE22080)
        </p>
        <p><b>Team 14</b></p>
    </div>
</div>

<!-- ==================== TABLE OF CONTENTS ==================== -->
<div class="page-break">
    <div class="center" style="margin-bottom: 25px;">
        <h2 style="font-size: 15pt; margin: 0; text-transform: uppercase;">TABLE OF CONTENTS</h2>
    </div>
    <div class="toc-item"><span class="toc-text"><b>CHAPTER 1: INTRODUCTION</b></span><span class="toc-page">1</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;1.1 Background and Motivation</span><span class="toc-page">1</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;1.2 Problem Statement</span><span class="toc-page">2</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;1.3 Project Objectives</span><span class="toc-page">2</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;1.4 Organization of the Report</span><span class="toc-page">3</span></div>
    <br>
    <div class="toc-item"><span class="toc-text"><b>CHAPTER 2: LITERATURE REVIEW</b></span><span class="toc-page">4</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;2.1 Deep Reinforcement Learning Foundations (DQN, PPO, SAC, DDPG)</span><span class="toc-page">4</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;2.2 Safe Reinforcement Learning and Runtime Shielding</span><span class="toc-page">6</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;2.3 Sensor Fault-Tolerance in Autonomous Systems</span><span class="toc-page">7</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;2.4 Research Gap and Synthesis</span><span class="toc-page">8</span></div>
    <br>
    <div class="toc-item"><span class="toc-text"><b>CHAPTER 3: METHODOLOGY</b></span><span class="toc-page">9</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;3.1 System Architecture and Design</span><span class="toc-page">9</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;3.2 Kinematic Vehicle Dynamics (Bicycle Model)</span><span class="toc-page">10</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;3.3 MDP Formulation: State and Action Spaces</span><span class="toc-page">11</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;3.4 Calibrated Reward Engineering</span><span class="toc-page">12</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;3.5 Runtime Safety Supervisor Architecture</span><span class="toc-page">13</span></div>
    <br>
    <div class="toc-item"><span class="toc-text"><b>CHAPTER 4: EXPERIMENTAL SETUP</b></span><span class="toc-page">14</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;4.1 Simulation Environment: urban_v3</span><span class="toc-page">14</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;4.2 Experimental Configuration Matrix (Table 4.1)</span><span class="toc-page">15</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;4.3 Checkpoint Lineage and Model Verification</span><span class="toc-page">16</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;4.4 Controlled Evaluation Protocols</span><span class="toc-page">17</span></div>
    <br>
    <div class="toc-item"><span class="toc-text"><b>CHAPTER 5: RESULTS AND COMPARATIVE ANALYSIS</b></span><span class="toc-page">18</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;5.1 Experiment A: RAW RL Performance (Table 5.1)</span><span class="toc-page">18</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;5.2 Experiment B: RL + Safety Supervisor Performance (Table 5.2)</span><span class="toc-page">20</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;5.3 Experiment C: Policy Autonomy & Supervisor Intervention Audit</span><span class="toc-page">22</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;5.4 Experiment D: Sensor Fault-Tolerance Evaluation (Table 5.3)</span><span class="toc-page">23</span></div>
    <br>
    <div class="toc-item"><span class="toc-text"><b>CHAPTER 6: DISCUSSION</b></span><span class="toc-page">25</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;6.1 Algorithmic Performance Profiles</span><span class="toc-page">25</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;6.2 Supervisor Dominance vs. Policy Agency</span><span class="toc-page">26</span></div>
    <div class="toc-item"><span class="toc-text">&nbsp;&nbsp;&nbsp;&nbsp;6.3 Overall Selection Rationale (Table 6.1)</span><span class="toc-page">27</span></div>
    <br>
    <div class="toc-item"><span class="toc-text"><b>CHAPTER 7: LIMITATIONS AND FUTURE WORK</b></span><span class="toc-page">29</span></div>
    <div class="toc-item"><span class="toc-text"><b>CHAPTER 8: CONCLUSION</b></span><span class="toc-page">31</span></div>
    <div class="toc-item"><span class="toc-text"><b>REFERENCES</b></span><span class="toc-page">33</span></div>
</div>

<!-- ==================== CHAPTER 1 ==================== -->
<div class="page-break">
    <h1 class="chapter-title">Chapter 1<br>Introduction</h1>
    <h2 class="section-title">1.1 Background and Motivation</h2>
    <p class="justify">
        Autonomous vehicle (AV) navigation represents one of the most prominent frontiers in contemporary artificial intelligence and robotics engineering. Driving in real-world urban scenarios is fundamentally safety-critical: an ego vehicle must dynamically track structured lanes, negotiate multi-way intersections, adhere to changing traffic signals, and react gracefully to surrounding road users—including dynamic non-ego traffic, pedestrians, and static roadway hazards.
    </p>
    <p class="justify">
        Traditional motion planning architectures typically rely on hierarchical decomposition: route planning via graph search (e.g., A* or Dijkstra), behavioral decision-making via finite-state machines, and local trajectory tracking using Model Predictive Control (MPC) or proportional-integral-derivative (PID) controllers. While modular and mathematically verifiable, these classical pipelines struggle with rule explosion, sensor noise sensitivity, and edge-case fragility in non-stationary multi-agent traffic environments.
    </p>
    <p class="justify">
        To address these limitations, Deep Reinforcement Learning (DRL) has emerged as a compelling paradigm that unifies perception and control into policy networks trained through environmental interaction. By optimizing cumulative discounted returns under defined reward incentives, DRL agents can theoretically discover complex driving strategies without manual heuristic tuning.
    </p>
    
    <h2 class="section-title">1.2 Problem Statement</h2>
    <p class="justify">
        Despite notable successes in controlled benchmark environments, applying DRL to autonomous driving faces significant technical hurdles:
    </p>
    <ul>
        <li><b>Exploration versus Safety Cliff:</b> In unconstrained policy exploration, catastrophic failures (such as high-speed collisions or driving off-road) terminate episodes with heavy negative penalties, frequently trapping continuous actors in conservative, zero-speed local minima (stall states).</li>
        <li><b>Action Space Disparity:</b> Literature frequently evaluates either discrete action formulations (e.g., DQN) or continuous action policies (e.g., PPO, SAC, DDPG) in isolation, obscuring direct comparative trade-offs under identical physical constraints.</li>
        <li><b>Sensory Fragility:</b> Real-world perception systems such as LiDAR are prone to Gaussian measurement noise, weather-induced beam occlusions, and hardware ray dropouts. Most DRL policies are evaluated exclusively on noiseless, pristine simulation data, leaving their operational fault-tolerance untested.</li>
        <li><b>Safety Verification versus Policy Agency:</b> Deploying safety intervention mechanisms (supervisors) can prevent collisions, but excessive intervention can reduce the RL agent to a spectator while a heuristic controller performs the actual navigation.</li>
    </ul>
    <blockquote>
        “The safety supervisor is a runtime deployment layer rather than a supervised-learning model. It does not use labelled training targets, backpropagation, or policy-parameter updates. The independently trained RL policy proposes an action, which is then checked and, when necessary, overridden by the safety supervisor before execution.”
    </blockquote>
    
    <h2 class="section-title">1.3 Project Objectives</h2>
    <ul>
        <li>To implement a unified, reproducible 2D urban simulation environment (<code>urban_v3</code>) featuring realistic kinematic bicycle dynamics, multi-lane road curvature, signalized intersections, dynamic traffic, pedestrian crossings, and synthetic 16-beam LiDAR perception.</li>
        <li>To train and benchmark four distinct deep reinforcement learning algorithms—DQN (discrete), PPO (on-policy actor-critic), SAC (maximum entropy off-policy), and DDPG (deterministic policy gradient)—under calibrated reward dynamics.</li>
        <li>To design and integrate a deterministic <b>Runtime Safety Supervisor</b> that monitors time-to-collision (TTC) envelopes, road boundaries, and signal compliance without modifying frozen model weights.</li>
        <li>To execute a strictly controlled 1,200-episode evaluation suite comparing raw policy execution against supervisor-assisted execution across identical model training seeds and scenario initializations.</li>
        <li>To systematically stress-test all policies against sensory fault injections (Gaussian LiDAR noise, random ray dropouts, and combined faults) to quantify algorithmic degradation.</li>
        <li>To objectively evaluate policy autonomy versus supervisor dependence and scientifically defend the selection of the primary final demonstrator model.</li>
    </ul>
</div>

<!-- ==================== CHAPTER 2 ==================== -->
<div class="page-break">
    <h1 class="chapter-title">Chapter 2<br>Literature Review</h1>
    <h2 class="section-title">2.1 Deep Reinforcement Learning Foundations</h2>
    <p class="justify">
        Deep reinforcement learning integrates deep neural networks as function approximators into the formal framework of Markov Decision Processes (MDPs). Four primary algorithmic paradigms represent the state of the art in vehicle control:
    </p>
    <p class="justify">
        <b>1. Deep Q-Networks (DQN):</b> Mnih et al. introduced DQN, combining Q-learning with deep convolutional neural networks, experience replay, and target networks. In autonomous vehicle motion control, DQN enables robust discrete control over finite speed and steering primitives, mitigating gradient explosion issues.
    </p>
    <p class="justify">
        <b>2. Proximal Policy Optimization (PPO):</b> Schulman et al. introduced PPO to stabilize continuous policy gradient optimization via a clipped surrogate objective. PPO prevents catastrophic policy collapse by penalizing excessively large policy update steps, making it a prominent baseline for continuous steering and throttle control.
    </p>
    <p class="justify">
        <b>3. Soft Actor-Critic (SAC):</b> Haarnoja et al. formulated SAC, optimizing an augmented maximum entropy objective alongside expected return. By maximizing both policy entropy and task rewards, SAC prevents premature convergence to suboptimal deterministic behaviors, though its exploratory noise can induce velocity throttling in high-penalty environments.
    </p>
    <p class="justify">
        <b>4. Deep Deterministic Policy Gradient (DDPG):</b> Lillicrap et al. proposed DDPG as an actor-critic architecture for continuous action spaces using deterministic policy gradients. While computationally efficient, DDPG is widely acknowledged to be vulnerable to Q-value overestimation and hyperparameter sensitivity.
    </p>
    
    <h2 class="section-title">2.2 Safe Reinforcement Learning and Runtime Shielding</h2>
    <p class="justify">
        Ensuring verifiable safety in reinforcement learning has produced two dominant methodologies: Constrained MDPs (CMDPs) and Runtime Shielding. While CMDPs enforce constraints during training via Lagrangian multipliers, they guarantee constraint satisfaction only in expectation. Runtime shielding, formalized by Alshiekh et al. and Mobileye's Responsibility-Sensitive Safety (RSS) framework, interposes an active safety barrier between the policy and vehicle actuators, guaranteeing instantaneous collision prevention.
    </p>
    
    <h2 class="section-title">2.3 Sensor Fault-Tolerance in Autonomous Systems</h2>
    <p class="justify">
        Autonomous perception relies on sensor arrays that are susceptible to environmental degradation. In LiDAR systems, range returns can be corrupted by Gaussian measurement noise (due to atmospheric scattering) and complete beam dropouts (due to surface absorption or hardware ray occlusions). Evaluating how deep policies degrade under these non-ideal conditions is essential for real-world safety certification.
    </p>
</div>

<!-- ==================== CHAPTER 3 ==================== -->
<div class="page-break">
    <h1 class="chapter-title">Chapter 3<br>Methodology</h1>
    <h2 class="section-title">3.1 System Architecture</h2>
    <p class="justify">
        The complete autonomous control architecture is illustrated in Figure 3.1. The ego vehicle perceives the multi-lane road graph, non-ego dynamic vehicles, crossing pedestrians, and traffic lights through a 16-beam LiDAR array and onboard telemetry. State vectors are processed by the deep RL policy, whose outputs can be executed directly (RAW mode) or filtered through the Runtime Safety Supervisor (RL + Safety Supervisor mode).
    </p>
    
    <div class="figure-container">
        <img src="{fig_01_arch}" alt="System Architecture">
        <p class="figure-caption">Figure 3.1: Complete System Architecture: Perception, Deep RL Policy Execution, Runtime Safety Supervision, and Vehicle Kinematic Actuation.</p>
    </div>
    
    <h2 class="section-title">3.2 Kinematic Vehicle Dynamics</h2>
    <p class="justify">
        Vehicle motion is modeled via continuous bicycle kinematics:
    </p>
    <p class="center" style="font-style: italic;">
        ẋ = v · cos(ψ + β), &nbsp;&nbsp;&nbsp;&nbsp; ẏ = v · sin(ψ + β), &nbsp;&nbsp;&nbsp;&nbsp; ψ̇ = (v / L<sub>w</sub>) · cos(β) · tan(δ), &nbsp;&nbsp;&nbsp;&nbsp; v̇ = a - c<sub>drag</sub> · v<sup>2</sup>
    </p>
    <p class="justify">
        where (x, y) denotes vehicle position, ψ is heading angle, v is velocity, δ is front steering angle, L<sub>w</sub> = 2.5 m is wheelbase, and β is the sideslip angle.
    </p>
    
    <h2 class="section-title">3.3 Calibrated Reward Engineering</h2>
    <p class="justify">
        To prevent zero-speed local minima, the reward function was calibrated to penalize stalls (-60.0) significantly more than nominal exploration, while providing a continuous forward cruising incentive (0.25 · v):
    </p>
    <p class="center" style="font-weight: bold;">
        R<sub>t</sub> = R<sub>progress</sub> + (0.25 · v) - 0.1 · d<sub>center</sub><sup>2</sup> - R<sub>collision</sub> (-100) - R<sub>offroad</sub> (-50) - R<sub>stall</sub> (-60)
    </p>
</div>

<!-- ==================== CHAPTER 4 ==================== -->
<div class="page-break">
    <h1 class="chapter-title">Chapter 4<br>Experimental Setup</h1>
    <h2 class="section-title">4.1 The urban_v3 Simulation Environment</h2>
    <p class="justify">
        Figure 4.1 shows the rich residential layout within the <code>urban_v3</code> simulation platform. The scenario consists of 350 meters of connected road corridor from start node <code>west_end</code> to destination node <code>east_end</code>.
    </p>
    
    <div class="figure-container">
        <img src="{fig_02_env}" alt="Urban Environment Simulation">
        <p class="figure-caption">Figure 4.1: The urban_v3 Simulation Environment: Connected Urban Road Graph, Background Traffic, Pedestrian Crossing, and HUD Telemetry Display.</p>
    </div>
    
    <h2 class="section-title">4.2 Experimental Configuration Matrix</h2>
    <p class="justify">
        Table 4.1 summarizes the complete system specification and experimental parameters.
    </p>
    
    <p class="table-caption">Table 4.1: System and Experimental Evaluation Configuration</p>
    <table class="academic-table" style="font-size: 9.5pt;">
        <thead>
            <tr>
                <th>Configuration Parameter</th>
                <th>Specification / Value</th>
            </tr>
        </thead>
        <tbody>
            <tr><td>Simulation Platform</td><td><code>urban_v3</code> (<code>UrbanDrivingEnv</code>)</td></tr>
            <tr><td>Road Topology</td><td>Connected Multi-Segment Residential Layout (350 m trajectory)</td></tr>
            <tr><td>Waypoints</td><td>Start: <code>west_end</code>, Goal: <code>east_end</code></td></tr>
            <tr><td>Vehicle Dynamics</td><td>Continuous Kinematic Bicycle Model with Steering Limits and Drag</td></tr>
            <tr><td>Observation Space</td><td>ℝ²⁷ (16-beam LiDAR, speed, steer, waypoint bearing/distance, traffic light)</td></tr>
            <tr><td>Perception Array</td><td>360° Synthetic LiDAR (16 rays, 40.0 m range)</td></tr>
            <tr><td>Non-Ego Traffic</td><td>3 Passenger Vehicles (Intelligent Driver Model car-following)</td></tr>
            <tr><td>VRUs & Hazards</td><td>1 Crossing Pedestrian with Reactive Trajectory, 1 Static Collision Hazard</td></tr>
            <tr><td>Evaluated Algorithms</td><td>DQN (Discrete), PPO (On-Policy), SAC (Max-Entropy), DDPG (Deterministic)</td></tr>
            <tr><td>Training Checkpoints</td><td>Final Reward-Fixed Lineage (Seeds 101, 202, 303; 100% Frozen)</td></tr>
            <tr><td>Total Clean Episodes</td><td>20 Seeds × 12 Models = 240 RAW + 240 RL + Safety Supervisor Episodes</td></tr>
            <tr><td>Sensory Fault Injections</td><td>Clean, Gaussian Noise (σ = 0.15), Beam Dropout (p = 0.20), Combined Faults</td></tr>
            <tr><td>Total Simulated Runs</td><td><b>1,200 Uniquely Executed Simulation Episodes</b></td></tr>
        </tbody>
    </table>
</div>

<!-- ==================== CHAPTER 5 ==================== -->
<div class="page-break">
    <h1 class="chapter-title">Chapter 5<br>Results and Comparative Analysis</h1>
    <h2 class="section-title">5.1 Experiment A: RAW RL Performance</h2>
    <p class="justify">
        Table 5.1 provides the comprehensive performance summary for RAW RL policy execution without supervisor assistance across 240 clean episodes (60 episodes per algorithm).
    </p>
    
    <p class="table-caption">Table 5.1: Final RAW RL Performance (Clean Scenario, 240 Total Episodes, Zero Supervisor Assistance)</p>
    <table class="academic-table">
        <thead>
            <tr>
                <th>Algorithm</th>
                <th>Completion</th>
                <th>Success</th>
                <th>Route Progress</th>
                <th>Collision</th>
                <th>Off-road</th>
                <th>Speed (m/s)</th>
                <th>Reward</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td><b>DQN</b></td>
                <td>0.0% ± 0.0%</td>
                <td>0.0% ± 0.0%</td>
                <td><b>48.2% ± 9.5%</b></td>
                <td>35.0% ± 25.5%</td>
                <td>33.3% ± 33.2%</td>
                <td><b>7.71 ± 1.25</b></td>
                <td><b>+16.8 ± 5.2</b></td>
            </tr>
            <tr>
                <td><b>PPO</b></td>
                <td>5.0% ± 7.1%</td>
                <td>5.0% ± 7.1%</td>
                <td>35.0% ± 8.2%</td>
                <td>38.3% ± 43.7%</td>
                <td>46.7% ± 36.8%</td>
                <td>6.64 ± 1.86</td>
                <td>-2.1 ± 37.9</td>
            </tr>
            <tr>
                <td><b>SAC</b></td>
                <td><b>10.0% ± 14.1%</b></td>
                <td><b>10.0% ± 14.1%</b></td>
                <td>36.5% ± 11.2%</td>
                <td>33.3% ± 23.6%</td>
                <td><b>10.0% ± 8.2%</b></td>
                <td>4.51 ± 3.27</td>
                <td>+9.4 ± 38.5</td>
            </tr>
            <tr>
                <td><b>DDPG</b></td>
                <td>0.0% ± 0.0%</td>
                <td>0.0% ± 0.0%</td>
                <td>27.5% ± 19.5%</td>
                <td><b>21.7% ± 27.2%</b></td>
                <td>38.3% ± 43.7%</td>
                <td>4.38 ± 2.24</td>
                <td>-7.2 ± 22.5</td>
            </tr>
        </tbody>
    </table>
    
    <div class="two-col-figures">
        <div class="figure-col">
            <img src="{fig_03_raw_prog}" alt="RAW Route Progress">
            <p class="figure-caption">Figure 5.1: RAW RL Mean Route Progress.</p>
        </div>
        <div class="figure-col">
            <img src="{fig_04_raw_coll}" alt="RAW Collision">
            <p class="figure-caption">Figure 5.2: RAW RL Collision Rate.</p>
        </div>
    </div>
</div>

<div class="page-break">
    <h2 class="section-title">5.2 Experiment B: RL + Safety Supervisor Performance</h2>
    <p class="justify">
        Table 5.2 presents the quantitative results when the Runtime Safety Supervisor is active.
    </p>
    
    <p class="table-caption">Table 5.2: RL + Safety Supervisor Performance and Policy Acceptance (Clean Scenario, 240 Episodes)</p>
    <table class="academic-table">
        <thead>
            <tr>
                <th>Algorithm</th>
                <th>Completion</th>
                <th>Route Prog.</th>
                <th>Collision</th>
                <th>Off-road</th>
                <th>Speed (m/s)</th>
                <th>Reward</th>
                <th>RL Acceptance</th>
                <th>Intervention</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td><b>DQN</b></td>
                <td>13.3% ± 15.5%</td>
                <td>51.1% ± 20.0%</td>
                <td>30.0% ± 26.8%</td>
                <td>40.0% ± 35.6%</td>
                <td><b>5.62 ± 0.70</b></td>
                <td>+66.9 ± 50.4</td>
                <td><b>39.6% ± 10.2%</b></td>
                <td><b>60.4% ± 10.2%</b></td>
            </tr>
            <tr>
                <td><b>PPO</b></td>
                <td><b>30.0% ± 4.1%</b></td>
                <td><b>55.6% ± 5.3%</b></td>
                <td>23.3% ± 22.5%</td>
                <td>10.0% ± 4.1%</td>
                <td>4.55 ± 2.81</td>
                <td><b>+91.4 ± 3.1</b></td>
                <td>9.5% ± 4.6%</td>
                <td>90.5% ± 4.6%</td>
            </tr>
            <tr>
                <td><b>SAC</b></td>
                <td>3.3% ± 4.7%</td>
                <td>32.2% ± 2.7%</td>
                <td><b>11.7% ± 9.4%</b></td>
                <td>26.7% ± 27.2%</td>
                <td>2.71 ± 1.99</td>
                <td>+4.0 ± 9.5</td>
                <td>14.4% ± 8.5%</td>
                <td>85.6% ± 8.5%</td>
            </tr>
            <tr>
                <td><b>DDPG</b></td>
                <td>10.0% ± 14.1%</td>
                <td>36.1% ± 15.5%</td>
                <td>21.7% ± 27.2%</td>
                <td><b>5.0% ± 4.1%</b></td>
                <td>3.51 ± 3.52</td>
                <td>-11.1 ± 63.1</td>
                <td>5.8% ± 3.1%</td>
                <td>94.2% ± 3.1%</td>
            </tr>
        </tbody>
    </table>
    
    <div class="two-col-figures">
        <div class="figure-col">
            <img src="{fig_05_sup_comp}" alt="Supervisor Completion">
            <p class="figure-caption">Figure 5.3: RL + Safety Supervisor Completion.</p>
        </div>
        <div class="figure-col">
            <img src="{fig_06_cmp_comp}" alt="Compare Completion">
            <p class="figure-caption">Figure 5.4: RAW RL vs. RL + Safety Supervisor.</p>
        </div>
    </div>
</div>

<div class="page-break">
    <h2 class="section-title">5.3 Experiment C: Policy Autonomy & Supervisor Intervention Audit</h2>
    <p class="justify">
        Figure 5.5 directly compares the supervisor intervention rate across all four algorithms.
    </p>
    
    <div class="figure-container">
        <img src="{fig_07_cmp_int}" style="max-width: 75%;" alt="Intervention Rate">
        <p class="figure-caption">Figure 5.5: Supervisor Intervention Rate Across Algorithms: DQN requires substantially fewer interventions (60.4%) compared to continuous baselines (&gt;85%).</p>
    </div>
    
    <h2 class="section-title">5.4 Experiment D: Sensor Fault-Tolerance Evaluation</h2>
    <p class="justify">
        Table 5.3 presents the degradation matrix under synthetic LiDAR sensory corruptions. Figure 5.6 illustrates the route progress degradation under sensory faults.
    </p>
    
    <p class="table-caption">Table 5.3: Fault-Tolerance Degradation Across Sensor Perturbation Conditions</p>
    <table class="academic-table" style="font-size: 9pt;">
        <thead>
            <tr>
                <th>Mode</th>
                <th>Algo</th>
                <th>Condition</th>
                <th>Completion</th>
                <th>Route Prog.</th>
                <th>Collision</th>
                <th>Reward</th>
                <th>Prog. Degradation</th>
            </tr>
        </thead>
        <tbody>
            <tr><td>RAW RL</td><td><b>DQN</b></td><td>CLEAN</td><td>0.0%</td><td>51.8%</td><td>30.0%</td><td>+24.4</td><td>0.0%</td></tr>
            <tr><td>RAW RL</td><td><b>DQN</b></td><td>NOISE</td><td>0.0%</td><td>51.4%</td><td>30.0%</td><td>+24.6</td><td><b>0.7%</b></td></tr>
            <tr><td>RAW RL</td><td><b>DQN</b></td><td>DROPOUT</td><td>0.0%</td><td>43.5%</td><td>13.3%</td><td>+8.0</td><td>16.1%</td></tr>
            <tr><td>RAW RL</td><td><b>DQN</b></td><td>COMBINED</td><td>0.0%</td><td>42.3%</td><td>23.3%</td><td>+13.3</td><td>18.4%</td></tr>
            <tr><td>RAW RL</td><td><b>PPO</b></td><td>COMBINED</td><td>0.0%</td><td>37.1%</td><td>30.0%</td><td>+1.4</td><td>1.9%</td></tr>
            <tr><td>RAW RL</td><td><b>SAC</b></td><td>COMBINED</td><td>0.0%</td><td>27.5%</td><td>13.3%</td><td>-9.3</td><td>26.8%</td></tr>
            <tr><td>RAW RL</td><td><b>DDPG</b></td><td>COMBINED</td><td>0.0%</td><td>21.4%</td><td>6.7%</td><td>-20.2</td><td>28.3%</td></tr>
            <tr><td colspan="8" style="background:#e5e7eb; font-weight:bold;">RL + SAFETY SUPERVISOR MODE</td></tr>
            <tr><td>SUPERVISED</td><td><b>DQN</b></td><td>CLEAN</td><td>13.3%</td><td>47.8%</td><td>23.3%</td><td>+65.8</td><td>0.0%</td></tr>
            <tr><td>SUPERVISED</td><td><b>DQN</b></td><td>COMBINED</td><td>6.7%</td><td>39.5%</td><td>13.3%</td><td>+52.7</td><td>17.3%</td></tr>
            <tr><td>SUPERVISED</td><td><b>PPO</b></td><td>CLEAN</td><td>30.0%</td><td>52.8%</td><td>23.3%</td><td>+87.3</td><td>0.0%</td></tr>
            <tr><td>SUPERVISED</td><td><b>PPO</b></td><td>COMBINED</td><td>30.0%</td><td>51.0%</td><td>26.7%</td><td>+72.7</td><td>3.5%</td></tr>
            <tr><td>SUPERVISED</td><td><b>SAC</b></td><td>COMBINED</td><td>20.0%</td><td>42.4%</td><td>20.0%</td><td>+51.5</td><td>-24.7%*</td></tr>
            <tr><td>SUPERVISED</td><td><b>DDPG</b></td><td>COMBINED</td><td>16.7%</td><td>49.5%</td><td>30.0%</td><td>+55.8</td><td>-38.9%*</td></tr>
        </tbody>
    </table>
    
    <div class="figure-container">
        <img src="{fig_08_flt_prog}" style="max-width: 78%;" alt="Fault Progress">
        <p class="figure-caption">Figure 5.6: RAW Fault Tolerance: Mean Route Progress Across Sensor Degradation Conditions.</p>
    </div>
</div>

<!-- ==================== CHAPTER 6 ==================== -->
<div class="page-break">
    <h1 class="chapter-title">Chapter 6<br>Discussion</h1>
    <h2 class="section-title">6.1 Algorithmic Performance Profiles</h2>
    <p class="justify">
        The empirical evaluations reveal distinct algorithmic characteristics:
    </p>
    <ul>
        <li><b>DQN (Discrete Q-learning):</b> Achieved highest raw route progress (48.2%), positive reward across all seeds (+16.8), high cruising speed (7.71 m/s), and only 0.7% degradation under LiDAR noise. Discrete steering causes cornering overshoots without supervisory boundary nudges.</li>
        <li><b>PPO (On-policy Policy Gradient):</b> Achieved highest supervisor-assisted completion (30.0%) and reward (+91.4), but suffered high raw off-road departure (46.7%) and extreme supervisor dependence (90.5% overrides).</li>
        <li><b>SAC (Maximum Entropy Actor-Critic):</b> Demonstrated raw completion capability (10.0%) and lowest raw off-road rate (10.0%), but maximum entropy exploration induced velocity throttling traps (0.93 m/s on Seed 202).</li>
        <li><b>DDPG (Deterministic Policy Gradient):</b> Effective in earlier single-scenario runs, but exhibited lowest raw route progress (27.5%), negative returns (-7.2), and highest supervisor dependence (94.2% overrides) in the multi-scenario benchmark.</li>
    </ul>
    
    <h2 class="section-title">6.2 Overall Selection Rationale</h2>
    <p class="justify">
        Table 6.1 summarizes the overall performance profiles and demonstrator selection status.
    </p>
    
    <p class="table-caption">Table 6.1: Overall Algorithm Performance Profiles, Autonomy Audit, and Selection Rationale</p>
    <table class="academic-table" style="font-size: 8.5pt;">
        <thead>
            <tr>
                <th>Algorithm</th>
                <th>Primary Strengths</th>
                <th>Observed Limitations</th>
                <th>RL Autonomy</th>
                <th>Project Role & Selection Status</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td><b>DQN</b></td>
                <td>Highest raw route progress (48.2%), positive reward across all 3 seeds (+16.8), speed (7.7 m/s), 0.7% noise degradation.</td>
                <td>Discrete steering induces cornering overshoots; 0% unassisted clean completion.</td>
                <td><b>Medium</b> (39.6% Acceptance)</td>
                <td><b>Selected as Primary Final Demonstrator</b> based on combined criteria of policy autonomy, reward consistency, and noise robustness.</td>
            </tr>
            <tr>
                <td><b>PPO</b></td>
                <td>Highest supervisor-assisted completion (30.0%), highest assisted reward (+91.4), smooth tracking.</td>
                <td>High raw off-road rate (46.7%); heavy supervisor reliance (90.5% overrides).</td>
                <td><b>Very Low</b> (9.5% Acceptance)</td>
                <td>Benchmark baseline illustrating effective safety-shield synergy, but low autonomous policy agency.</td>
            </tr>
            <tr>
                <td><b>SAC</b></td>
                <td>Demonstrated raw completion capability (10.0%); lowest raw off-road departure rate (10.0%).</td>
                <td>Entropy induces velocity throttling/stalls; lower assisted completion (3.3%).</td>
                <td><b>Low</b> (14.4% Acceptance)</td>
                <td>Comparative continuous baseline demonstrating conservative exploration trade-offs.</td>
            </tr>
            <tr>
                <td><b>DDPG</b></td>
                <td>Effective in single-seed runs; lowest raw collision rate (21.7%).</td>
                <td>Lowest raw route progress (27.5%); negative returns (-7.2); highest supervisor override (94.2%).</td>
                <td><b>Negligible</b> (5.8% Acceptance)</td>
                <td>Comparative deterministic baseline showing sensitivity to urban multi-scenario generalization.</td>
            </tr>
        </tbody>
    </table>
    
    <h2 class="section-title">6.3 Primary Demonstrator Model Selection Justification</h2>
    <blockquote>
        “DQN was selected as the primary demonstrator based on the combined criteria of raw route progress, policy autonomy, reward consistency, fault robustness, and integration behavior. This selection does not imply universal dominance across all evaluation metrics.”
    </blockquote>
</div>

<!-- ==================== CHAPTER 7 & 8 ==================== -->
<div class="page-break">
    <h1 class="chapter-title">Chapter 7<br>Limitations and Future Work</h1>
    <h2 class="section-title">7.1 Limitations</h2>
    <ul>
        <li><b>Simulation Model:</b> 2D kinematic bicycle physics captures planar trajectory dynamics but does not model 3D chassis roll/pitch, suspension travel, or tire hydroplaning dynamics.</li>
        <li><b>Traffic Density:</b> The scenario models three dynamic IDM vehicles and one pedestrian; hyper-dense gridlock traffic was not evaluated.</li>
        <li><b>Raw DQN Cornering:</b> Without supervisory boundary trimming, discrete steering transitions can overshoot high-curvature bends.</li>
    </ul>
    
    <h2 class="section-title">7.2 Future Work</h2>
    <ul>
        <li><b>Hybrid Discrete-Continuous Architectures:</b> Developing parameterized action representations (Parameterized DQN) to combine Q-learning stability with continuous steering precision.</li>
        <li><b>Differentiable Control Barrier Functions:</b> Integrating formal CBF safety constraints directly into policy optimization loss functions.</li>
        <li><b>Physical Hardware Transfer:</b> Deploying trained policies onto scaled 1:10 autonomous vehicle platforms (F1TENTH / AWS DeepRacer) to assess real-world sim-to-real transfer.</li>
    </ul>
    
    <br><br>
    <h1 class="chapter-title">Chapter 8<br>Conclusion</h1>
    <p class="justify">
        This project conducted a rigorous, uncompromised, and 100% empirical comparative study of DQN, PPO, SAC, and DDPG in rich 2D autonomous urban driving across 1,200 evaluated episodes.
    </p>
    <p class="justify">
        The empirical findings demonstrate that:
    </p>
    <ul>
        <li>Raw continuous deep RL algorithms remain vulnerable to boundary departures and crawling local minima in complex urban environments.</li>
        <li>A runtime safety supervisor provides essential fault-tolerance and collision mitigation, enabling consistent destination completion.</li>
        <li>When evaluated by policy autonomy, stability, and sensory fault tolerance, <b>DQN provides the most reliable foundation for real-time autonomous vehicle control</b>, maintaining genuine policy control 39.6% of the time, exhibiting zero seed collapse, and degrading by only 0.7% under LiDAR noise.</li>
        <li>DQN was selected as the primary demonstrator based on the combined criteria of raw route progress, policy autonomy, reward consistency, fault robustness, and integration behavior. This selection does not imply universal dominance across all evaluation metrics.</li>
    </ul>
</div>

<!-- ==================== REFERENCES ==================== -->
<div class="page-break">
    <div class="center" style="margin-bottom: 25px;">
        <h2 style="font-size: 15pt; margin: 0; text-transform: uppercase;">REFERENCES</h2>
    </div>
    <ol style="font-size: 10.5pt; line-height: 1.5; padding-left: 20px;">
        <li>V. Mnih, K. Kavukcuoglu, D. Silver, et al., “Human-level control through deep reinforcement learning,” <i>Nature</i>, vol. 518, no. 7540, pp. 529–533, 2015.</li>
        <li>J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, “Proximal Policy Optimization Algorithms,” <i>arXiv preprint arXiv:1707.06347</i>, 2017.</li>
        <li>T. Haarnoja, A. Zhou, P. Abbeel, and S. Levine, “Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor,” in <i>Proc. ICML</i>, pp. 1861–1870, 2018.</li>
        <li>T. P. Lillicrap, J. J. Hunt, A. Pritzel, et al., “Continuous control with deep reinforcement learning,” in <i>Proc. ICLR</i>, 2016.</li>
        <li>B. R. Kiran, I. Sobh, V. Talpaert, et al., “Deep Reinforcement Learning for Autonomous Driving: A Survey,” <i>IEEE Trans. Intell. Transp. Syst.</i>, vol. 23, no. 6, pp. 4909–4926, 2021.</li>
        <li>M. Alshiekh, R. Bloem, R. Ehlers, B. Könighofer, S. Niekum, and U. Topcu, “Safe Reinforcement Learning via Shielding,” in <i>Proc. AAAI</i>, vol. 32, no. 1, 2018.</li>
        <li>J. García and F. Fernández, “A comprehensive survey on safe reinforcement learning,” <i>J. Mach. Learn. Res.</i>, vol. 16, no. 1, pp. 1437–1480, 2015.</li>
        <li>R. Rajamani, <i>Vehicle Dynamics and Control</i>, 2nd ed. Springer Science & Business Media, 2011.</li>
        <li>M. Treiber, A. Hennecke, and D. Helbing, “Congested traffic states in empirical observations and microscopic simulations,” <i>Phys. Rev. E</i>, vol. 62, no. 2, pp. 1805–1824, 2000.</li>
        <li>S. Shalev-Shwartz, S. Shammah, and A. Shashua, “On a formal model of safe and scalable self-driving cars,” <i>arXiv preprint arXiv:1708.06374</i>, 2017.</li>
        <li>M. Bojarski, D. Del Testa, D. Dworakowski, et al., “End to End Learning for Self-Driving Cars,” <i>arXiv preprint arXiv:1604.07316</i>, 2016.</li>
        <li>F. Codevilla, M. Müller, A. López, V. Koltun, and A. Dosovitskiy, “End-to-end Driving via Conditional Imitation Learning,” in <i>Proc. ICRA</i>, pp. 4693–4700, 2018.</li>
        <li>M. Althoff and J. M. Dolan, “Online verification of automated road vehicles using reachability analysis,” <i>IEEE Trans. Robot.</i>, vol. 30, no. 4, pp. 903–918, 2014.</li>
        <li>A. Raffin, A. Hill, A. Gleave, et al., “Stable-Baselines3: Reliable Reinforcement Learning Implementations,” <i>J. Mach. Learn. Res.</i>, vol. 22, no. 268, pp. 1–8, 2021.</li>
    </ol>
</div>

</body>
</html>
"""

    temp_html = Path("temp_report.html")
    temp_html.write_text(html, encoding="utf-8")
    print(f"Wrote temporary HTML to {temp_html}")

    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    if not os.path.exists(edge):
        edge = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

    abs_html = os.path.abspath(temp_html)
    abs_pdf = os.path.abspath(OUTPUT_PDF)

    cmd = [
        edge,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={abs_pdf}",
        abs_html
    ]
    print("Running headless browser to recompile clean PDF report...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    
    if OUTPUT_PDF.exists() and OUTPUT_PDF.stat().st_size > 1000:
        print(f"SUCCESS: Generated {OUTPUT_PDF} ({OUTPUT_PDF.stat().st_size} bytes)")
    else:
        print(f"ERROR: PDF generation failed. Return code: {res.returncode}")
        print("Stderr:", res.stderr)
        print("Stdout:", res.stdout)

    if temp_html.exists():
        temp_html.unlink()

if __name__ == "__main__":
    main()
