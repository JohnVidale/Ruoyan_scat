#!/usr/bin/env python
# coding: utf-8
# Ruoyan Wang 7/2023
# This program simulates scattering acoustic wavefield by Salvus,
# scatters are depicted as random heterogeneity 
# located in the middle of a square homogenous medium.
# 
# reminder: the generated data are saved in p.waveforms.get[0].get_receiver_data
# model names: "scattering layer width (in grids)" + "o/g/gh/gv"
# o-original, g-gaussian, gh/gv-gaussian and then horizontal/vertical move

# %%     import packages and set up salvus
import os
import numpy                  as np
from   numpy import linalg    as LA
import xarray                 as xr
import scipy                  as sp
import salvus.namespace       as sn
import salvus.toolbox.toolbox as st
import matplotlib.pyplot      as plt
import timeit
import sys

from obspy.core import read
from obspy.core import Trace
from obspy.core import Stream
from salvus.flow import api
from salvus.flow import simple_config as sc
from salvus.mesh import simple_mesh as sm
SALVUS_FLOW_SITE_NAME = os.environ.get("SITE_NAME", "local")

from pro1_model import pro1_create_model, generate_filename
from pro1_model import vr2ds, widen, smooth2ds
from pro1_model import move
from pro2_waveform_plot import model_plot, preprocess, waveform_plot, PlotConfig, process_correlation, plot_stream

# %%  model set-up 
ss = 40*1000                # (m), square size for the domain
limin = -2*ss               # larger than the computation domain 'ss' for absorbing boundary
limax = 2*ss
nx = 1000                   # int( (limax-limin)/grid ) 
ny = nx                     # number of points
grid = (limax-limin)/nx
raW = 200                   # raW: random layer width (in grids)
hoW = int((nx - raW)/2)     # hoW: homogenous layer width (one side)
bg_v = 11200.0              # background velocity
bg_r = 12200.0              # background density
delta_v = 0.1               # heterogeneity strength of velocity
delta_r = 0.1               # heterogeneity strength of rho, zero or the same with delta_v
end_time = 20               # (s) waveform time window length

# - move the heterogeneity
vshift = 10                  # vertical
hshift = 10                  # horizontal
# source and stations
xloc = ss - 1000            # xloc of upper right station (m)
yloc = ss - 1000            # yloc of upper right station (m)
num_sta = 101               # number of stations on each side

ricker_f = 1.5              # center frequency of ricker source (Hz)
epw = 4.0                   # elements per wavelength
to = 4                      # tensor order
sub_homo = 1                # subtract the homogenous waveform or not
cpu_count = 6               # CPUs in calculation

# cross-correlation
cc_delta = 0.05
ccConfig = {
    'srate': 1/cc_delta,
    'ss': ss,
    'tarr_beg': 0,
    'cc_twin': 1,
    'cc_len': 0.3, #*{cc_twin}= (seconds)
    'cc_delta': cc_delta,
    'cc_interp1d': 10
}
#%% make domain
start = timeit.default_timer()
p = sn.Project.from_domain(
    path="square"+str(ss),
    domain=sn.domain.dim2.BoxDomain(x0=-ss, x1=ss, y0=-ss, y1=ss),
    load_if_exists=True,
)
# - guassian smooth
save_smooth = 1             # save the smoothed model as nc file
smooth_v = 1                # whether gaussian smooth it
if delta_r != 0: smooth_r = 1           
else: smooth_r = 0
sigma_x = 0.7               # gaussian smooth coefficients
sigma_y = sigma_x

# - heterogeneity
layer_type = 'random'           # heterogenous layer type: 'random' / 'topo'(graphy)
if layer_type == 'topo':
    lambda_ratio = 1            # lambda of topography / lambda of wavefield
    peakT = 2                   # the amplitude of topography (in grids)
    lambda_w = bg_v/ricker_f    # wavelength (lambda) of wavefield
    lambda_topo = lambda_ratio * lambda_w     # wavelength of topography
    lenTratio = lambda_topo/(limax-limin)     # lambda of topography / the entire y length
else:
    peakT = ''
    lenTratio = ''
    lambda_ratio = ''

# - increase the width
wide_v = 0
wide_r = 0
incr_width = 1 # one way
w_width = raW + 2*incr_width # the width after widen


# %% -- generate the model
fig_index = 1
ds, model_file = pro1_create_model(limin = limin, limax = limax, nx = nx, ny = ny, raW = raW,
                      bg_v = bg_v, bg_r = bg_r, delta_v = delta_v, delta_r = delta_r, 
                      peakT = peakT, lenTratio = lenTratio, lambda_ratio = lambda_ratio,
                      layer_type = layer_type, fig_index = fig_index)
model_name = model_file[15:-3]   # 'rW16_v112_r122_dV10_gs0.7'

ds_g = smooth2ds(ds, nx = nx, ny = ny, bg_v=bg_v, bg_r=bg_r,
                smooth_v=smooth_v, smooth_r=smooth_r, sigma_x=sigma_x)
model_file_g = generate_filename(limax, nx, raW, bg_v, bg_r, delta_v, layer_type, lambda_ratio=lambda_ratio, sigma=sigma_x)
if not os.path.exists(f'.\model\{model_file_g}'):
    print(f'Model name: {model_file_g}')
    ds_g.to_netcdf(path=f'.\model\{model_file_g}')

#% -- vertical and horizontal move 
model_name_g = model_file_g[15:-3]
ds_h = move(ds_g,shift=hshift,direction='h')
ds_v = move(ds_g,shift=vshift,direction='v')
# - save the model in project like 'rW16_v112_r122_dV10_gs0.7_h10'
def add_to_project(ds, model_name, suffix):
    model = sn.model.volume.cartesian.GenericModel(name=model_name+suffix, data=ds)
    if model_name not in p.simulations.list():
        p.add_to_project(model, overwrite=True)
    return model
modelg = add_to_project(ds_g, model_name_g, '')
modelh = add_to_project(ds_h, model_name_g, '_h'+str(hshift))
modelv = add_to_project(ds_v, model_name_g, '_v'+str(vshift))
models = [modelg,modelh,modelv]

#% -- increase the width of heterogeneity
if wide_v or wide_r:
    vp = ds.VP.data
    rho = ds.RHO.data
    vp_w = widen(vp, nx = nx, ny = ny, raW = raW, bg_v = bg_v,
                delta_v = delta_v, incr_width = incr_width*wide_v)
    rho_w = widen(rho, nx = nx, ny = ny, raW = raW, bg_v = bg_r,  
                delta_v = delta_v, incr_width = incr_width*wide_r)
    ds_w = vr2ds(vp_w, rho_w, limin = limin, limax = limax, nx = nx, ny = ny, )
    ds_wg = smooth2ds(ds_w, nx=nx, ny=ny, bg_v=bg_v, bg_r=bg_r, smooth_v=smooth_v, smooth_r=smooth_r, sigma_x=sigma_x)
    model = sn.model.volume.cartesian.GenericModel(name=str(w_width)+"g", data=ds_wg)
    p.add_to_project(model, overwrite=True)

#%% -- add source and stations to the project
if p.events.list() != ['left', 'right']:
    src = sn.simple_config.source.cartesian.ScalarPoint2D(x=-xloc, y=0, f=1.0) # force in N*m
    recs1 = [
        sn.simple_config.receiver.cartesian.Point2D(
            y = y,
            x = -xloc, 
            network_code="L", 
            station_code=f"{i}",
            fields=["phi"],
        )
        for i, y in enumerate(np.linspace(-yloc,yloc,num_sta))
    ]
    recs2 = [
        sn.simple_config.receiver.cartesian.Point2D(
            y = y,
            x = xloc,
            network_code="R",
            station_code=f"{i}",
            fields=["phi"],
        )
        for i, y in enumerate(np.linspace(-yloc,yloc,num_sta))
    ]
    p += sn.Event(event_name="left", sources=src, receivers=recs1)
    p += sn.Event(event_name="right", sources=src, receivers=recs2)

# -- plot velocity model
fig_index = 2
model_plot(ds_g, limax=limax, xloc=xloc, yloc=yloc, fig_index=fig_index)

# -- event configuration and absorbing boundary
# - event configuration
ec = sn.EventConfiguration(
    wavelet=sn.simple_config.stf.Ricker(center_frequency=ricker_f),
    waveform_simulation_configuration=sn.WaveformSimulationConfiguration(
        end_time_in_seconds=end_time
    ),
)
# - absorbing boundary
# Define coupled Clayton-Enqist / Kosloff, damping boundaries at the the remaining side-sets.
ab = sn.AbsorbingBoundaryParameters(
    reference_velocity=int(ds.VP.max()),   # highest wave speed
    number_of_wavelengths=3,                    # between 3-7 seems to work quite well, start with 3 and increase if any reflection
    reference_frequency=ec.wavelet.center_frequency,  #Try using the dominant frequency of ricker  
    free_surface=False,
)

fmax = 2*ec.wavelet.center_frequency # 3.0
vp = ds.VP.data
hmax = vp.min() / fmax / epw
nelem_x = int(ss / hmax)
nelem_y = int(ss / hmax)
print(f'Mesh size for calculation: {hmax:.2f}. Number of meshes (x,y): {nelem_x}, {nelem_y}')

# --  homogenous simulation configuration and computation
homo_model = ('homo' f"_v{int(bg_v//100)}_" f"r{int(bg_r//100)}")
if homo_model not in p.simulations.list():
    mc = sn.ModelConfiguration(
    background_model=sn.model.background.homogeneous.IsotropicAcoustic(
        rho=bg_r, vp=bg_v
        )
    )
    p.add_to_project(
    sn.SimulationConfiguration(
        name=homo_model,
        max_frequency_in_hertz=fmax,
        elements_per_wavelength=epw,
        tensor_order=to,
        model_configuration=mc,
        event_configuration=ec,
        absorbing_boundaries=ab,
        ),
    overwrite=True,
    )
    p.simulations.launch(
        simulation_configuration=homo_model,
        events=p.events.list(),
        site_name=SALVUS_FLOW_SITE_NAME,#'mistyearth',
        ranks_per_job=cpu_count,
        extra_output_configuration={
        "volume_data": {
            "sampling_interval_in_time_steps": 1,
            "fields": ["phi"],
            },
        },
    )
    p.simulations.query(block=True)

#% --  Heterogenous simulation settings
        # all models (gaussian, -horizontal, |vertical)
def create_simulation_config(sim_name, model, fmax, epw, to, ec, ab):
    """
    Create and return a simulation configuration object.
    """
    return sn.SimulationConfiguration(
        name=sim_name,
        max_frequency_in_hertz=fmax,
        elements_per_wavelength=epw,
        tensor_order=to,
        model_configuration=sn.ModelConfiguration(
            background_model=sn.model.background.from_volume_model(model),
            volume_models=[sim_name],
        ),
        event_configuration=ec,
        absorbing_boundaries=ab,
    )

notew = model_name_g    # 'rW16_v112_r122_dV10_gs0.7' model_name: a note for width (and all parameters)
simulation_names = [notew+'',notew+'_h'+str(hshift),notew+'_v'+str(vshift)] # names for all simulations
for count, sim_name in enumerate(simulation_names):
    print(f'Simulation No. {count+1}: {sim_name}')
    simulation_config = create_simulation_config(sim_name, models[count], fmax, epw, to, ec, ab)
    p.add_to_project(simulation_config, overwrite=True)

# %   check the mesh size 
mesh=p.simulations.get_mesh(simulation_names[0])
xelem= mesh.get_element_nodes()[:,:,0]
yelem= mesh.get_element_nodes()[:,:,1]
print(f'Real Mesh size for calculation is {mesh._hmin()[0]:.2f} (min), {mesh._hmax()[0]:.2f} (max)') # xelem,yelem,
# p.viz.nb.simulation_setup(simulation_names[0], events=p.events.list())

# %  calculate simulations
stop = timeit.default_timer()
os.system("say 'pre-calc done'")
print(f'Pre-calc time: {(stop-start):.4f} s')
start = timeit.default_timer()

for sim_name in simulation_names:
    if sim_name in p.simulations.list():
        p.simulations.launch(
            simulation_configuration=sim_name,
            events=p.events.list(),
            site_name=SALVUS_FLOW_SITE_NAME,#'mistyearth',
            ranks_per_job=cpu_count,
            extra_output_configuration={
            "volume_data": {
                "sampling_interval_in_time_steps": 1,
                "fields": ["phi"],
                },
            },
        )
        p.simulations.query(block=True)
stop = timeit.default_timer()
os.system("say 'done'")
print(f'Simulations calculation time: {(stop-start):.4f} s')

# %%  Preprocess salvus data to obspy stream
st_left, st_right = preprocess(p, sub_homo, ss=ss, w=notew, hshift=hshift, vshift=vshift, homonam=homo_model, xloc=xloc, recn=num_sta, bg_v=bg_v)

# %  plot (parameters setting st the beginning)
# right: 1 is right stations = forward scattering
# ver: 0-horizontal shift, 1-vertical shift
shift_name = ['radial','transverse']
slicegap = 5            # plot gap between traces, (0,slicegap,2*slicegap,...)
fig_index = 100

config_left_radial = PlotConfig(w=notew, right=0, ver=0, ss=ss, xloc=xloc, tshift=0, slicegap=slicegap, fig_ind=fig_index)
config_left_transverse = PlotConfig(w=notew, right=0, ver=1, ss=ss, xloc=xloc, tshift=0, slicegap=slicegap, fig_ind=fig_index+1)
config_right_radial = PlotConfig(w=notew, right=1, ver=0, ss=ss, xloc=xloc, tshift=0, slicegap=slicegap, fig_ind=fig_index+2)
config_right_transverse = PlotConfig(w=notew, right=1, ver=1, ss=ss, xloc=xloc, tshift=0, slicegap=slicegap, fig_ind=fig_index+3)

waveform_plot(st_left[0], st_left[1], config_left_radial)
waveform_plot(st_left[0], st_left[2], config_left_transverse)
waveform_plot(st_right[0], st_right[1], config_right_radial)
waveform_plot(st_right[0], st_right[2], config_right_transverse)

# %% Cross-correlation compute
# Synthetic test
# stc = st_left[0]
# stref1 = st_left[1]
# stref2 = st_left[2]
# for trc, tr1, tr2 in zip(stc,stref1,stref2):
#     tr1.data =  np.concatenate((np.zeros(50),trc.data[:-50]))
#     tr2.data =  np.concatenate((np.zeros(100),trc.data[:-100]))
# st_left_copy = [stc,stref1,stref2] 

cc_left, dt_left, cc_right, dt_right, cc_ttt = process_correlation(st_left, st_right, notew, **ccConfig)

# %% Cross-correlation stack
right = 1
cc_type = 0
type_name = ['dt','cc']
# time_range = st_left[0].stats.npts*st_left[0].stats.delta
if right == 0:
    if cc_type == 1:
        ccst1 = cc_left[0] # radial
        ccst2 = cc_left[1] # transverse
    else:
        ccst1 = dt_left[0] # radial
        ccst2 = dt_left[1] # transverse
    st = st_left[0]
    tplus = 15#time_range - ccConfig['cc_twin'] - 2*ccConfig['cc_delta'] - st[0].stats.t1
    tminus = 0
    stack_title = 'Back scattering'
elif right == 1:
    if cc_type == 1:
        ccst1 = cc_right[0] 
        ccst2 = cc_right[1]
    else:
        ccst1 = dt_right[0] 
        ccst2 = dt_right[1]
    st = st_right[0]
    tplus = 7#time_range - ccConfig['cc_twin'] - 2*ccConfig['cc_delta'] - st[0].stats.t1
    tminus = 1#st[50].stats.t1
    stack_title = 'Forward scattering'

stack1 = np.zeros(int((tplus+tminus)/cc_delta))
stack2 = np.zeros(int((tplus+tminus)/cc_delta))
for cc_tr1, cc_tr2, tr in zip(ccst1,ccst2,st):
    cc_tr1.stats.t1 = tr.stats.t1
    cc_tr2.stats.t1 = tr.stats.t1
    stack_sta = int((round(tr.stats.t1-tminus,2))*(1/cc_delta))
    stack_end = int((round(tr.stats.t1+tplus,2))*(1/cc_delta))
    stack1 = stack1 + cc_tr1[stack_sta:stack_end]
    stack2 = stack2 + cc_tr2[stack_sta:stack_end]
print(len(stack1), len(cc_tr1[stack_sta:stack_end]))
stack1 = stack1/len(st) #len(st):number of traces
stack2 = stack2/len(st)
tt = np.arange(0,len(stack1))*cc_delta-tminus

# %% Cross-correlation plot
plt.figure()
plt.plot(tt,stack1)
plt.plot(tt,stack2)
if cc_type == 1: 
    # plt.ylim(0,1.05)
    plt.ylabel('Cross-correlation Coefficient')
else: 
    # plt.ylim(-0.2,2.2)
    plt.ylabel('Time shift (s)')
plt.xlabel('Time (s)')
plt.legend(['Radial', 'Transverse'])
plt.grid(linewidth = 1., alpha = 0.5)
plt.title(f'{stack_title} ({type_name[cc_type]})')

plt.figure()
cc_sta_ind = int(cc_ttt[0]/cc_delta)
cc_end_ind = int(cc_ttt[-1]/cc_delta)
ttt1 = np.arange(0,len(st_left[0][1]))*cc_delta
cc_right_transverse = PlotConfig(w=notew, right=1, ver=1, ss=ss, xloc=xloc, tshift=0, slicegap=slicegap, fig_ind=fig_index+4, stream_type=type_name[cc_type])

plot_stream(ccst1, cc_right_transverse, color='#1f77b4')
plt.title(f'{stack_title}: Radial shift ({type_name[cc_type]})')
config = cc_right_transverse
if config.stream_type == 'dt':
    scale_bar_length = config.trace_amp
    scale_bar_x = 0.9 * plt.xlim()[1]  
    scale_bar_y = 0.01 * plt.ylim()[1] + plt.ylim()[0]
    plt.plot([scale_bar_x, scale_bar_x], [scale_bar_y, scale_bar_y + scale_bar_length], 'k-', lw=2)
    plt.text(scale_bar_x + 0.1, scale_bar_y + scale_bar_length / 2, '1 s', verticalalignment='center')


plt.figure()
plot_stream(ccst2, cc_right_transverse, color='#ff7f0e')
plt.title(f'{stack_title}: T shift ({type_name[cc_type]})')
config = cc_right_transverse
if config.stream_type == 'dt':
    scale_bar_length = config.trace_amp
    scale_bar_x = 0.90 * plt.xlim()[1]  
    scale_bar_y = 0.01 * plt.ylim()[1] + plt.ylim()[0]
    plt.plot([scale_bar_x, scale_bar_x], [scale_bar_y, scale_bar_y + scale_bar_length], 'k-', lw=2)
    plt.text(scale_bar_x + 0.1, scale_bar_y + scale_bar_length / 2, '1 s', verticalalignment='center')



# In[ ]: print the directories of simulations
# for wavefield animation check
# pathl = (
#     p.simulations.get_simulation_output_directory(
#         simulation_configuration=notew, event=p.events.list()[1])
# )
# pathr = (
#     p.simulations.get_simulation_output_directory(
#         simulation_configuration=homo_model, event=p.events.list()[1])
# )
# print(pathl,'\n',pathr)

# In[]: only in jupyter
# fig_index = 2
# plt.figure(figsize=(6*1.2,6), num = fig_index)
# p.viz.nb.waveforms(
#     data=['16rg','16rgv'],
#     receiver_field="phi",
# )

# # In[92]: only in jupyter
# p.waveforms.get(data_name="16topo", events="left")[0].plot(
#     component="A",
#     receiver_field="phi",
#     begin_time_in_seconds=2,
#     plot_types=["shotgather","wiggles"],
# )

plt.show()