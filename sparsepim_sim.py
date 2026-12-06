#!/usr/bin/env python

'''
SparsePIM Accelerator functional simulator / trace generator
                        Initially written by (uegook 11/05/2024)
                        Modified by (uegook 01/09/2026)
This version of the simulator operates with the FP16 inputs and returns FP16 outputs
The data placement assumes interleaving
Simulator operates with DDR4 DRAM with 128 columns of size 128 bits = 8 x FP16
'''

import math
import numpy as np
import sys, os, argparse, scipy.io, copy
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.io import loadmat
from scipy.sparse import csc_matrix
from ddr_address_old import dram_encode
# from DRAM_address import encode
import time
import utils.utils as utils
from config import *


# Argument parsing
parser = argparse.ArgumentParser(description='Generate a random sparse matrix and save to files.')

parser.add_argument('-mat', '--mat', type=str, default='nasa2910.mtx', help='Input matrix file')
parser.add_argument('-Tfm', '--tiling_factor_m', type=int, default=1, help='Tiling factor of the MK matrix')
parser.add_argument('-Tfn', '--tiling_factor_n', type=int, default=16, help='Tiling factor of the KN matrix')
parser.add_argument('-tau_m', '--tau_m', type=int, default=2, help='Output buffer size (row)')
parser.add_argument('-tau_n', '--tau_n', type=int, default=1024, help='Output buffer size (col)')
parser.add_argument('-b', '--bank', type=int, default=0, help='Bank id to simulate')
parser.add_argument('-o', '--out_folder', type=str, default="trace_any", help="Output folder name (default: 'trace_tau')")

args = parser.parse_args()

# Preprocessing the input matrix and generating DRAM layout
prep = utils.preprocessing(args.tiling_factor_m, args.tiling_factor_n, args.tau_m, args.tau_n, args.mat, args.bank, args.out_folder).process()

# Parsed data from preprocessing
MKarr          = prep.MKarr
KNarr          = prep.KNarr
cpu_res        = prep.cpu_res
DRAM_ARRAY     = prep.DRAM_ARRAY
row_num        = prep.row_num
ptr_rows_stn   = prep.ptr_rows_stn
ptr_rows_str   = prep.ptr_rows_str
val_rows_stn   = prep.val_rows_stn
val_rows_str   = prep.val_rows_str
stn_tiles      = prep.stn_tiles
str_tiles      = prep.str_tiles
trace_list     = prep.trace_list
tau_m          = prep.tau_m
tau_n          = prep.tau_n

out_buff = np.zeros((tau_m, tau_n), dtype = float)
print("Output buffer shape:", out_buff.shape)

# Counters
debug_cnt = utils.DebugCounters()
eff = 0

# default simulating bank
bank = 0

# print("all rows:", ptr_rows_stn[-1], val_rows_stn[-1], val_rows_str[-1])

# print("this is length:", len(pointers_stn), len(pointers_str))
# print(ptr_rows_stn)
# print(ptr_rows_str)
# print(val_rows_stn)
# print(val_rows_str)

flag = 0

print("Starting the simulation...")
ptr_len = ptr_rows_stn[1] - ptr_rows_stn[0]
for i in tqdm(range(len(ptr_rows_stn)-1)):
    # print(f"Working on tile {i} / {len(ptr_rows_stn)-2}")
    for j in range(len(ptr_rows_str)-1):
        last_stn_ptr, last_str_ptr = -1, -1
        flag = 0
        for r1 in range(ptr_rows_stn[i], ptr_rows_stn[i+1]):
            if flag ==1:
                break
            for c1 in range(DRAM_NCOLS):
                if flag ==1:
                    break
                stn_ptr_chunk = utils.read_mem_to_buf(trace_list, debug_cnt.cycle, DRAM_ARRAY, bank, r1, c1)
                debug_cnt.debug_counters(r1)
                # print("stn_ptr_chunk:", stn_ptr_chunk)
                r2 = r1 + (j-i)*ptr_len + ptr_rows_stn[-1]
                str_ptr_chunk = utils.read_mem_to_buf(trace_list, debug_cnt.cycle, DRAM_ARRAY, bank, r2, c1)
                debug_cnt.debug_counters(r2)
                # print("str_ptr_chunk:", str_ptr_chunk)
                for k in range(len(stn_ptr_chunk)):
                    if flag == 1:
                        break
                    if last_stn_ptr==-1:
                        last_str_ptr, last_stn_ptr = str_ptr_chunk[k], stn_ptr_chunk[k]
                        continue
                    stn_nnz = stn_ptr_chunk[k] - last_stn_ptr
                    # print("stn_nnz", stn_nnz, stn_ptr_chunk[k], last_stn_ptr)
                    str_nnz = str_ptr_chunk[k] - last_str_ptr
                    # print("a", stn_nnz, str_nnz)
                    if stn_nnz < 0 or str_nnz < 0:
                        flag = 1
                        break
                    if stn_nnz>0 and str_nnz>0:
                        stn_val_addr, stn_idx_addr = utils.addr_gen(last_stn_ptr, stn_ptr_chunk[k], val_rows_stn[i])
                        str_val_addr, str_idx_addr = utils.addr_gen(last_str_ptr, str_ptr_chunk[k], val_rows_str[j])
                        debug_cnt.cycle_inc(2)
                        # print("b",stn_val_addr, str_val_addr, stn_idx_addr, str_idx_addr)
                        for p in range(0, len(stn_val_addr), stn_tiles):
                            start_stn_idx = 0
                            if p==0:
                                start_stn_idx = last_stn_ptr%DRAM_COLSZ
                            stn_val_buffer = []
                            stn_row_buffer = []
                            last_stn = stn_tiles
                            end_stn_idx = DRAM_COLSZ*stn_tiles
                            if p+stn_tiles >= len(stn_val_addr):
                                end_stn_idx = (stn_nnz+last_stn_ptr%DRAM_COLSZ)-p*DRAM_COLSZ
                                last_stn = math.ceil(end_stn_idx/DRAM_COLSZ)
                            for n in range(last_stn):
                                stn_val_buffer_item = utils.read_mem_to_buf(trace_list, debug_cnt.cycle, DRAM_ARRAY, bank, stn_val_addr[p+n][0], stn_val_addr[p+n][1])
                                debug_cnt.debug_counters(stn_val_addr[p+n][0])
                                stn_val_buffer.append(stn_val_buffer_item)
                            for n in range(last_stn):
                                stn_row_buffer_item = utils.read_mem_to_buf(trace_list, debug_cnt.cycle, DRAM_ARRAY, bank, stn_idx_addr[p+n][0], stn_idx_addr[p+n][1])
                                debug_cnt.debug_counters(stn_idx_addr[p+n][0])
                                stn_row_buffer.append(stn_row_buffer_item)
                                # print("stn_val_buffer", utils.mem_get(DRAM_ARRAY, stn_val_addr[p+n][0], stn_val_addr[p+n][1]))
                            # print("stn indices", start_stn_idx, end_stn_idx)
                            stn_val_buffer = np.concatenate(stn_val_buffer).tolist()[start_stn_idx:end_stn_idx]
                            stn_row_buffer = np.concatenate(stn_row_buffer).tolist()[start_stn_idx:end_stn_idx]
                            # print("cc", list(stn_row_buffer))
                            # print("stn_buffers", stn_val_buffer, stn_row_buffer)
                            for l in range(0, len(str_val_addr), str_tiles):
                                start_str_idx = 0
                                if l == 0:
                                    start_str_idx = last_str_ptr%DRAM_COLSZ
                                str_val_buffer = []
                                str_col_buffer = []
                                last_str = str_tiles
                                end_str_idx = DRAM_COLSZ*str_tiles
                                if l+str_tiles >= len(str_val_addr):
                                    end_str_idx = (str_nnz+last_str_ptr%DRAM_COLSZ)-l*DRAM_COLSZ
                                    last_str = math.ceil(end_str_idx/DRAM_COLSZ)
                                for m in range(last_str):
                                    str_val_buffer_item = utils.read_mem_to_buf(trace_list, debug_cnt.cycle, DRAM_ARRAY, bank, str_val_addr[l+m][0], str_val_addr[l+m][1])
                                    debug_cnt.debug_counters(str_val_addr[l+m][0])
                                    str_val_buffer.append(str_val_buffer_item)
                                for m in range(last_str):
                                    str_col_buffer_item = utils.read_mem_to_buf(trace_list, debug_cnt.cycle, DRAM_ARRAY, bank, str_idx_addr[l+m][0], str_idx_addr[l+m][1])
                                    debug_cnt.debug_counters(str_idx_addr[l+m][0])
                                    str_col_buffer.append(str_col_buffer_item)
                                    # print("str_col_buffer:", str_col_buffer)
                                    # print("str_temp_buf", utils.mem_get(DRAM_ARRAY, bank, str_idx_addr[l+m][0], str_idx_addr[l+m][1]))
                                # vrf = np.zeros((DRAM_COLSZ*stn_tiles, DRAM_COLSZ), dtype=float)
                                vrf = np.zeros((DRAM_COLSZ, DRAM_COLSZ), dtype=float)
                                # print("str indices", start_str_idx, end_str_idx)

                                str_val_buffer = np.concatenate(str_val_buffer).tolist()[start_str_idx:end_str_idx]
                                str_col_buffer = np.concatenate(str_col_buffer).tolist()[start_str_idx:end_str_idx]
                                # print("bb",str_col_buffer)
                                for vvr in range(0, len(stn_row_buffer), vrf.shape[0]):
                                    for vvc in range(0, len(str_col_buffer), vrf.shape[1]):
                                        for vr in range(vrf.shape[0]):
                                            for vc in range(vrf.shape[1]):
                                                # cycle_inc(1)
                                                if vr+vvr < len(stn_row_buffer) and vc+vvc < len(str_col_buffer):
                                                    # print("aa", stn_row_buffer[vr+vvr], str_col_buffer[vc+vvc])
                                                    vrf[vr, vc] = out_buff[stn_row_buffer[vr+vvr], str_col_buffer[vc+vvc]]  # get data from Output buffer to VRF

                                        debug_cnt.increment_util()
                                        for r in range(min(vrf.shape[0], len(stn_row_buffer)-vvr)):
                                            for t in range(min(vrf.shape[1], len(str_col_buffer)-vvc)):
                                                temp_val = stn_val_buffer[r+vvr]*str_val_buffer[t+vvc] # mult
                                                debug_cnt.increment_mac()
                                                vrf[r, t] = vrf[r, t] + temp_val # acc
                                                eff += 1
                                        for vr in range(vrf.shape[0]):
                                            for vc in range(vrf.shape[1]):
                                                # cycle_inc(1)
                                                if vr+vvr < len(stn_row_buffer) and vc+vvc < len(str_col_buffer):
                                                    out_buff[stn_row_buffer[vr+vvr], str_col_buffer[vc+vvc]] = vrf[vr, vc] # get data from VRF to Output buffer

                    last_str_ptr, last_stn_ptr = str_ptr_chunk[k], stn_ptr_chunk[k]
            # print(stn_ptr_chunk)
            time.sleep(0.1)
        for g in range(out_buff.shape[0]): # save to DRAM
            for h in range(0, out_buff.shape[1], DRAM_COLSZ):
                atom_buff = out_buff[g, h:min(out_buff.shape[1], h+DRAM_COLSZ)]
                gg = g+tau_m*i
                # print("ijgh", i, j, g, h, gg, h+tau_n*j)
                h += tau_n*j
                # if i==13 and g == 3 and h==416:
                #     print("t", gg, h, atom_buff)
                #     print(cpu_res[gg, h:h+DRAM_COLSZ])
                dram_col = h%(DRAM_COLSZ*DRAM_NCOLS)//DRAM_COLSZ
                dram_row = val_rows_str[-1] + gg*row_num + h//(DRAM_NCOLS*DRAM_COLSZ)
                if not all(val==0 for val in atom_buff):
                    utils.write_buf_to_mem(trace_list, debug_cnt.cycle, DRAM_ARRAY, atom_buff, bank, dram_row, dram_col)
                    debug_cnt.debug_counters(dram_row)
        out_buff = np.zeros((tau_m, tau_n), dtype=float)
print("Simulation completed.")

# check the results
ch_res = np.zeros((MKarr.shape[0], KNarr.shape[1]), dtype=float)
for i in range(ch_res.shape[0]):
    for j in range(0, ch_res.shape[1], DRAM_COLSZ):
        dram_row = val_rows_str[-1] + i*row_num + j//(DRAM_NCOLS*DRAM_COLSZ)
        dram_col = j%(DRAM_COLSZ*DRAM_NCOLS)//DRAM_COLSZ
        ch_res[i, j:min(ch_res.shape[1], j+DRAM_COLSZ)] = DRAM_ARRAY[bank, dram_row, dram_col][:min(ch_res.shape[1], j+DRAM_COLSZ)-j]
err_cnt = 0
print("Checking the result with CPU...")
for i in tqdm(range(cpu_res.shape[0])):
    for j in range(cpu_res.shape[1]):
        if cpu_res[i][j] != 0.0 or ch_res[i][j] != 0.0:
            if abs((ch_res[i][j] - cpu_res[i][j])/cpu_res[i][j])>0.01:
                err_cnt +=1
                # sys.exit(f"Error in row {i}, column {j} of the matrix: {ch_res[i][j]}!={cpu_res[i][j]}")
                print(f"Error in row {i}, column {j} of the matrix: {ch_res[i][j]}!={cpu_res[i][j]}")

print("No errors", err_cnt)

print("# DRAM: row hits = {}; row misses = {}".format(debug_cnt.row_hit, debug_cnt.row_miss))
print(f"DRAM row hit rate = {round(debug_cnt.row_hit/(debug_cnt.row_hit+debug_cnt.row_miss)*100, 2)}%")
print(f"# DRAM accesses = {debug_cnt.row_hit + debug_cnt.row_miss}")
print(f"# MAC ops = {debug_cnt.mac_cnt}")
# print("util = ", debug_cnt.util_cnt*DRAM_COLSZ*DRAM_COLSZ)
# print("eff = ", eff)


# for i in range(5):
#     print(ch_res[0, :20])
# print("ratio", eff/(util*DRAM_COLSZ*DRAM_COLSZ)*100)



