#!/usr/bin/env python
# coding: utf-8
# Ruoyan Wang 9/2023
# This program generates 2D heterogenous model,
# 1. random scatters are depicted as random heterogeneity 
# located in the middle of a square homogenous medium.
# 2. wavy scatters

# %%
import numpy as np
import xarray as xr
import scipy as sp
import os
import sys
import matplotlib.pyplot as plt

def generate_filename(limax, nx, raW, bg_v, bg_r, delta_v, layer_type, lambda_ratio='', sigma=None):
    filename = (f"{layer_type[:1]}_"
                f"li{limax//1000}k_"
                f"nx{nx}_"
                f"rW{raW}_"
                f"v{int(bg_v//100)}_"
                f"r{int(bg_r//100)}_"
                f"dV{int(delta_v*100)}")
    if sigma is not None:
        filename += f"_gs{sigma}"
    if lambda_ratio != '':
        filename += f"_tl{lambda_ratio}"    

    filename += ".nc"
    return filename

def pro1_create_model(limin=-40000, limax=40000, nx=100, ny=100, raW=16,
                      bg_v=11200.0, bg_r=12200.0, delta_v=0.1, delta_r=0,
                      peakT='', lenTratio='', lambda_ratio='',
                      layer_type='random', fig_index=1):
    """
    Creates a geological model with random or topographic layers and saves it as a netCDF file.
    """
    def random_layer(vp, delta_v):
        g2 = np.random.uniform(-1,1,[raW,ny])
        g1 = np.zeros((hoW, ny))
        g3 = np.zeros((hoW, ny))
        g = np.vstack((g1,g2,g3))
        vp = vp + g*bg_v*delta_v
        return vp

    def topo_layer(vp, delta_v, peakT, lenTratio):
        domain = np.zeros((nx,ny))
        hoW = int((nx - raW)/2)     # homogenous layer width (one side)
        lenT = int(lenTratio*ny)    # period of wavy topography
        for x in range(nx):
            y = hoW + round(np.sin(2*np.pi/lenT*x)*peakT)
            domain[x][:y] = 0
            domain[x][y:] = 1
            domain[x][hoW+raW:] = 0
        vp = bg_v * np.ones_like(xx)
        vp += np.transpose(domain)*bg_v*delta_v
        return vp

    grid = int((limax-limin)/(nx-1))
    hoW = int((nx - raW)/2)
    x = np.linspace(limin, limax, nx)
    y = np.linspace(limin, limax, ny)
    xx, yy = np.meshgrid(x, y, indexing="ij")

    model_file = generate_filename(limax, nx, raW, bg_v, bg_r, delta_v, layer_type, lambda_ratio)
    print(f'Model name: {model_file}')

    if not os.path.exists(f'./model/{model_file}'):
        vp = bg_v * np.ones_like(xx)
        rho = bg_r * np.ones_like(xx)
        if layer_type == 'random':
            vp = random_layer(vp, delta_v)
            if delta_r != 0:
                rho = vp*bg_r/bg_v
                #rho = random_layer(rho, nx, ny, raW, hoW, bg_r, delta_r)
        elif layer_type == 'topo':
            if peakT == '' or lenTratio == '':
                raise ValueError("peakT and lenTratio must be specified for topo layer type.")
            vp = topo_layer(vp, delta_v, peakT, lenTratio)
            rho = topo_layer(rho, delta_r, peakT, lenTratio)
        else:
            raise ValueError("Error: layer_type should be 'random' or 'topo'.")

        ds = xr.Dataset(
            data_vars={
                "VP": (["x", "y"], vp),
                "RHO": (["x", "y"], rho),
            },
            coords={"x": x, "y": y},
        )
        ds.to_netcdf(path=f'./model/{model_file}')
        ds.close()
        print(f'./model/{model_file}, finished saving')

    else:
        ds = xr.open_dataset(f'./model/{model_file}')
        ds.close()
        print(f'./model/{model_file}, File Exists')

    plt.figure(figsize=(6*1.2,6), num = fig_index)
    ds.VP.T.plot()
    plt.title(f'Model with {layer_type.capitalize()} Layer')
    #plt.show()
    return ds, model_file    


def vr2ds(vp, rho, limin = -40000, limax = 40000, nx = 100, ny = 100, ):
    # Generate a dataset from vp and rho arrays
    x = np.linspace(limin, limax, nx)
    y = np.linspace(limin, limax, ny)
    ds = xr.Dataset(
            data_vars={
                "VP": (["x", "y"], vp),
                "RHO": (["x", "y"], rho),
            },
            coords={"x": x, "y": y},
        )
    return ds


# %%
def smooth2ds(ds, nx=100, ny=100, bg_v=11200.0, bg_r=12200.0, smooth_v=1, smooth_r=1, sigma_x=0.7):
    def gaussian_smooth(vp, bg_v=11200.0, sigma_x=0.7, sigma_y=0.7,):
        from numpy import linalg as LA
        nx, ny = vp.shape
        bg = np.ones((nx,ny))*bg_v
        x1 = vp
        y1 = sp.ndimage.gaussian_filter(x1, sigma = [sigma_y, sigma_x])
        ratio = LA.norm(x1-bg,2)/LA.norm(y1-bg,2)
        v_g = (y1-bg)*ratio+bg
        return v_g
    
    # Check if smoothing is required for velocity or density
    if not smooth_v and not smooth_r:
        print('At least velocity or density need to be smoothed.')
        sys.exit()
    
    sigma_y = sigma_x
    vp_g = gaussian_smooth(ds.VP.data, bg_v=bg_v, sigma_x=sigma_x, sigma_y=sigma_y,) if smooth_v else ds.VP.data
    rho_g = gaussian_smooth(ds.RHO.data, bg_v=bg_r, sigma_x=sigma_x, sigma_y=sigma_y,) if smooth_r else ds.RHO.data

    limin = ds.coords['x'].values[0]
    limax = ds.coords['x'].values[-1]
    nx, ny = ds.dims['x'], ds.dims['y']
    ds_g = vr2ds(vp_g, rho_g, limin=limin, limax=limax, nx=nx, ny=ny, )

    return ds_g

# %%
def widen(vp_narrow, nx = 100, ny = 100, raW= 16,
          bg_v = 11200.0, delta_v = 0.1, incr_width = 1):
    import numpy as np
    
    narrow_width = raW
    homo_width = int(nx/2 - narrow_width/2 - incr_width)
    g1 = np.full((homo_width,ny),0,dtype=float)
    g2 = np.random.uniform(-1,1,[incr_width,ny])
    g3 = np.full((narrow_width,ny),0,dtype=float)
    g4 = np.random.uniform(-1,1,[incr_width,ny])
    g5 = np.full((homo_width,ny),0,dtype=float)
    gwide = np.vstack((g1,g2,g3,g4,g5))
    vp_wide = vp_narrow + gwide*bg_v*delta_v
    return vp_wide

def flip(ds,type='y',bg_v=''):
    x = np.array(ds.coords['x'].to_index())
    y = np.array(ds.coords['y'].to_index())
    v = ds.VP.data

    if type == 'y':
        vf = np.flip(v,1)
    elif type == 'a':
        bgv = bg_v * np.ones_like(v)
        vf = bgv - (v-bgv)
    dsf = xr.Dataset(
            data_vars={
                    "VP": (["x", "y"], vf),
                    "RHO": (["x", "y"], ds.rho.data),
                },
                coords={"x": x, "y": y},
    )
    return dsf

# %%
def move(ds,shift,direction='v'):
    dataset = ds
    x = np.array(ds.coords['x'].to_index())
    y = np.array(ds.coords['y'].to_index())
    if direction == 'v':
        vp_seg1 = dataset.VP[:,0:shift]
        vp_seg2 = dataset.VP[:,shift:-shift]
        vp_seg3 = dataset.VP[:,-shift:]
        #vp_seg2, vp_seg1
        vp_v = xr.concat([vp_seg3,vp_seg1,vp_seg2],'y')

        rho_seg1 = dataset.RHO[:,0:shift]
        rho_seg2 = dataset.RHO[:,shift:-shift]
        rho_seg3 = dataset.RHO[:,-shift:]
        #rho_seg2, rho_seg1
        rhov = xr.concat([rho_seg3,rho_seg1,rho_seg2],'y')
        ds_mv = xr.Dataset(
            data_vars={
                "VP": (["x", "y"], vp_v.data),
                "RHO": (["x", "y"], rhov.data),
            },
            coords={"x": x, "y": y},
        )

    elif direction == 'h':
        vp_seg1 = dataset.VP[0:shift,:]
        vp_seg2 = dataset.VP[shift:-shift,:]
        vp_seg3 = dataset.VP[-shift:,:]
        vp_seg2, vp_seg1
        vp_h = xr.concat([vp_seg3,vp_seg1,vp_seg2],'x')

        rho_seg1 = dataset.RHO[0:shift,:]
        rho_seg2 = dataset.RHO[shift:-shift,:]
        rho_seg3 = dataset.RHO[-shift:,:]
        rho_seg2, rho_seg1
        rhoh = xr.concat([rho_seg3,rho_seg1,rho_seg2],'x')

        ds_mv = xr.Dataset(
            data_vars={
                "VP": (["x", "y"], vp_h.data),
                "RHO": (["x", "y"], rhoh.data),
            },
            coords={"x": x, "y": y},
        )
    return ds_mv
