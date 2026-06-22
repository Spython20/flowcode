import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from matplotlib.widgets import Slider, Button

# path of second Blaschke root
# Real path from r(0) = 0.1 to r(1) = 0.99
def root(s):
    return 0.1 + 0.89 * s


# Derivative of the root path
def root_prime(s):
    return 0.89

# Interior critical point and critical value

# denominator of interior critical point    
def q(s):
    r = root(s)
    return np.sqrt(1.0 - abs(r) ** 2)

# derviative of denominator of interior critical point
def q_prime(s):
    r = root(s)
    rp = root_prime(s)

    return -np.real(rp * np.conj(r)) / q(s)

# full interior critical point
def critical_point(s):
    return (root(s)) / (1.0 + q(s))

# derivative of interior critical point
def critical_point_prime(s):
    numerator = (
        root_prime(s)* (1.0 + q(s)) - (q_prime(s)) * root(s)
    )

    denominator = (1.0 + q(s)) ** 2

    return numerator / denominator

# critical value of interior critical point
def critical_value(s):
    return -critical_point(s) ** 2


def critical_value_prime(s):
    return -2.0 * critical_point(s) * critical_point_prime(s)

# polynomial from Chris and William derivation

def P(s, z):
    return z ** 2 + critical_value(s)

# d/dz P
def P_prime(s, z):
    return 2.0 * z

# d/ds P
def P_dot(s, z):
    return critical_value_prime(s)


# Define V*n for ODE z'(s) = V(s,z(s)) n(s,z(s))
def velocity_field(s, z):
    return (
        -np.real(P_dot(s, z) / P(s,z)) * P(s,z) / P_prime(s, z)
    )



# construct nodes on the initial lemniscate \Gamma_0
number_of_angles = 100

# creates evenly spaced theta_j
theta = np.linspace(
    0.0,
    2.0 * np.pi,
    number_of_angles,
    endpoint=False
)

# derived equation for initial lemniscate
values = np.exp(1j * theta) - critical_value(0.0)

# computes initial values on \Gamma_0
positive_points = np.sqrt(values.astype(complex))
negative_points = -positive_points
initial_points = np.concatenate((positive_points, negative_points))

# reorder boundary points by polar angle for plotting purposes
initial_points = initial_points[np.argsort(np.angle(initial_points))]

number_of_nodes = len(initial_points)

# Solve the ODE for every boundary node simultaneously
# this function defines the RHS for Y'(s)
def ode_system(s, state):
    """
    The first N entries are x-coordinates.
    The final N entries are y-coordinates.
    """
    n = number_of_nodes

    z = state[:n] + 1j * state[n:] # state = [x_1, ..., x_N, y_1, ..., y_N]
    dz = velocity_field(s, z)

    return np.concatenate((dz.real, dz.imag))

# initial state for ODE system, which is the initial lemniscate
initial_state = np.concatenate(
    (initial_points.real, initial_points.imag)
)

solution = solve_ivp(
    ode_system,
    t_span=(0.0, 1.0), # integrate from s =0.0 to s=1.0
    y0=initial_state,
    method='RK45',
    dense_output=True,
    rtol=1e-10,
    atol=1e-12,
    max_step=1.0 / 500.0
)

# builds the curve at each s
def curve_at(s): 
    """Return all ODE-evolved boundary nodes at parameter s."""
    state = solution.sol(s) # state = [x_1(s), ..., x_N(s), y_1(s), ..., y_N(s)]; this is not the exact same array as the state from earilier, as this one is defined from the numerical solutions to the ODE

    n = number_of_nodes

    return state[:n] + 1j * state[n:] # recombines teh state array into complex numbers


# generate exact curve for each s for comparison
def exact_curve_at(s, samples=600):
    number_of_angles = samples // 2

    theta_exact = np.linspace(
        0.0,
        2.0 * np.pi,
        number_of_angles,
        endpoint=False
    )

    values = np.exp(1j * theta_exact) - critical_value(s)

    positive_points = np.sqrt(values.astype(complex))
    negative_points = -positive_points

    exact_points = np.concatenate(
        (positive_points, negative_points)
    )

    # put the points in order around the single-loop lemniscate
    exact_points = exact_points[
        np.argsort(np.angle(exact_points))
    ]

    return exact_points


# computes the path that the Blaschke root r(s) takes for visualization
root_path_samples = 800
s_root_path = np.linspace(0.0, 1.0, root_path_samples)
root_path_points = np.array([root(s) for s in s_root_path])


# ============================================================
# Figure and axes
# ============================================================

fig, (ax_ode, ax_exact) = plt.subplots(1, 2, figsize=(12, 5))
fig.subplots_adjust(bottom=0.22)

for ax in (ax_ode, ax_exact):
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.set_xlabel("Re(z)")
    ax.set_ylabel("Im(z)")
    ax.grid(True)

ax_ode.set_title("Boundary-velocity ODE evolution")
ax_exact.set_title("Direct Blaschke-root evolution")


# ============================================================
# Main curve artists
# ============================================================

ode_line, = ax_ode.plot(
    [], [], linewidth=2, label="ODE-evolved lemniscate"
)

exact_line, = ax_exact.plot(
    [], [], linewidth=2, label="Direct root-induced lemniscate"
)


# ============================================================
# Root-path artists
# ============================================================

# Gray line showing the whole path r([0,1])
ode_root_path_line, = ax_ode.plot(
    root_path_points.real,
    root_path_points.imag,
    color="gray",
    linewidth=1.5,
    alpha=0.8,
    label="Path of moving Blaschke root"
)

exact_root_path_line, = ax_exact.plot(
    root_path_points.real,
    root_path_points.imag,
    color="gray",
    linewidth=1.5,
    alpha=0.8,
    label="Path of moving Blaschke root"
)

# Fixed root at the origin
ode_origin_dot, = ax_ode.plot(
    [0], [0],
    "ko",
    markersize=6,
    label="Fixed root at 0"
)

exact_origin_dot, = ax_exact.plot(
    [0], [0],
    "ko",
    markersize=6,
    label="Fixed root at 0"
)

# Moving root r(s)
ode_root_dot, = ax_ode.plot(
    [], [],
    "ro",
    markersize=8,
    label="Current moving root $r(s)$"
)

exact_root_dot, = ax_exact.plot(
    [], [],
    "ro",
    markersize=8,
    label="Current moving root $r(s)$"
)


# ============================================================
# Text labels inside the plots
# ============================================================

ode_root_label = ax_ode.text(
    0, 0, "", color="red", fontsize=10, ha="left", va="bottom"
)

exact_root_label = ax_exact.text(
    0, 0, "", color="red", fontsize=10, ha="left", va="bottom"
)

ode_origin_label = ax_ode.text(
    0.03, 0.03, "fixed root 0", color="black", fontsize=9
)

exact_origin_label = ax_exact.text(
    0.03, 0.03, "fixed root 0", color="black", fontsize=9
)


ax_ode.legend(loc="upper right", fontsize=8)
ax_exact.legend(loc="upper right", fontsize=8)

figure_title = fig.suptitle("")


# ============================================================
# Draw both curves at the same value of s
# ============================================================

def draw_curves(s):
    # Left panel: ODE-evolved curve
    ode_points = curve_at(s)
    ode_closed = np.append(ode_points, ode_points[0])
    ode_line.set_data(ode_closed.real, ode_closed.imag)

    # Right panel: direct curve
    exact_points = exact_curve_at(s)
    exact_closed = np.append(exact_points, exact_points[0])
    exact_line.set_data(exact_closed.real, exact_closed.imag)

    # Current moving root
    current_root = root(s)

    ode_root_dot.set_data([current_root.real], [current_root.imag])
    exact_root_dot.set_data([current_root.real], [current_root.imag])

    # Slight offset for label so it does not sit directly on the dot
    dx = 0.04
    dy = 0.04

    ode_root_label.set_position((current_root.real + dx, current_root.imag + dy))
    ode_root_label.set_text(r"$r(s)$")

    exact_root_label.set_position((current_root.real + dx, current_root.imag + dy))
    exact_root_label.set_text(r"$r(s)$")

    figure_title.set_text(
        f"s = {s:.3f}    "
        f"r(s) = {current_root.real:.4f} "
        f"{current_root.imag:+.4f}i"
    )

    fig.canvas.draw_idle()


# ============================================================
# Shared slider
# ============================================================

slider_axis = fig.add_axes([0.18, 0.10, 0.62, 0.03])

s_slider = Slider(
    ax=slider_axis,
    label="s",
    valmin=0.0,
    valmax=1.0,
    valinit=0.0,
    valstep=0.001
)


def slider_changed(value):
    draw_curves(value)


s_slider.on_changed(slider_changed)


# ============================================================
# Play/Pause button
# ============================================================

button_axis = fig.add_axes([0.42, 0.025, 0.16, 0.05])

play_button = Button(
    ax=button_axis,
    label="Play"
)

playing = False
step_size = 0.005


def advance_animation():
    global playing

    if not playing:
        return

    new_s = s_slider.val + step_size
    if new_s > 1.0:
        new_s = 0.0

    s_slider.set_val(new_s)


def toggle_play_pause(event):
    global playing

    playing = not playing

    if playing:
        play_button.label.set_text("Pause")
        timer.start()
    else:
        play_button.label.set_text("Play")
        timer.stop()

    fig.canvas.draw_idle()


play_button.on_clicked(toggle_play_pause)


# ============================================================
# Timer
# ============================================================

timer = fig.canvas.new_timer(interval=30)
timer.add_callback(advance_animation)


# Initial draw
draw_curves(0.0)

plt.show()
