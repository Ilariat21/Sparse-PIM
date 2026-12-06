from itertools import cycle
import math
import sys, os, argparse
from typing import TextIO
import numpy as np
from scipy.io import loadmat
import matplotlib.pyplot as plt
from scipy.sparse import csc_matrix
from ddr_address_old import dram_encode
from config import *


def compress_array_to_csc(array):
    vals = []
    rows = []
    cols = [0]
    
    num_rows, num_cols = array.shape

    # Traverse each column
    for c in range(num_cols):
        count = 0  # Track non-zero elements in the current column
        for r in range(num_rows):
            if array[r, c] != 0:  # Check for non-zero entries
                vals.append(array[r, c])
                rows.append(r)
                count += 1
        # Update column pointer after processing each column
        cols.append(cols[-1] + count)
    
    return np.array(vals), np.array(rows), np.array(cols)

def compress_array_to_csr(array):
    vals = []
    cols = []
    rows = [0]
    
    num_rows, num_cols = array.shape

    # Traverse each row
    for r in range(num_rows):
        count = 0  # Track non-zero elements in the current row
        for c in range(num_cols):
            if array[r, c] != 0:  # Check for non-zero entries
                vals.append(array[r, c])
                cols.append(c)
                count += 1
        # Update row pointer after processing each row
        rows.append(rows[-1] + count)
    
    return np.array(vals), np.array(cols), np.array(rows)

def read_mat(mat, flag):
    data = loadmat(mat, struct_as_record=False, squeeze_me=True)

    if 'Problem' in data:
        problem = data['Problem']

        # Get the sparse matrix and name
        matrix = problem.A  # or problem.__dict__['A']
        name = problem.name
        if "/" in name:
            name = name.split("/")[-1]
        if isinstance(matrix, csc_matrix):
            dense_matrix = matrix.toarray()
            if flag:
                plt.spy(dense_matrix, markersize=0.1)
                plt.savefig(f"matrix_{name}.png")
                # plt.show()
                plt.clf()
            return dense_matrix
        else:
            print("Not a csc_matrix!")
    else:
        print("No 'Problem' key found")

def read_mtx(direc):
    f = open(direc, 'r')
    lines = f.readlines()
    first = 0
    mtx = np.zeros((100, 100), dtype = float)
    M, N, NNZ = 0, 0, 0
    for i in range(len(lines)):
        if lines[i][0] == "%":
            continue
        elif first == 0 and lines[i][0] != "%":
            first = 1
            token = lines[i].split()
            # print("this token", token)
            if len(token)!=3:
                break
            M, N, NNZ = int(token[0]), int(token[1]), int(token[2])
            mtx = np.zeros((M, N), dtype=float)
        else:
            token = lines[i].split()
            if len(token)<2:
                break
            elif len(token)==2:
                r, c, v = int(token[0]), int(token[1]), 1 
            # print(token, i)
            else:
                r, c, v = int(token[0]), int(token[1]), float(token[2])
            mtx[r-1, c-1] = v
    return mtx


def mem_get(DRAM_ARRAY, ba, ro, co):
    return DRAM_ARRAY[ba, ro, co]

# Place elements on the column of DRAM
def mem_set(DRAM_ARRAY, data, ba, ro, co, idx=None):      # idx in range(DRAM_COLSZ)
    if idx != None:
        DRAM_ARRAY[ba, ro, co, idx] = data    # (16b int, 16b int)
    else:
        DRAM_ARRAY[ba, ro, co] = data         # 1D-array of tuples

# Custom function to convert string to boolean
def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def gen_mem_tra(trace_list: TextIO, cycle: int, ba: int, ro: int, co: int, accty: str) -> None:
    trace_list.write('{}\t {}\t {}\n'.format(dram_encode(ba, ro, co), accty, cycle))


class DebugCounters:
    def __init__(self) -> None:
        self.prev_row = 9999
        self.row_hit = 0
        self.row_miss = 0
        self.mac_cnt = 0
        self.util_cnt = 0
        self.cycle = 1
        
    def cycle_inc(self, n: int = 1) -> int:
        self.cycle += n

    def debug_counters(self, row: int) -> None:
        if row == self.prev_row:
            self.row_hit += 1
        else:
            self.row_miss += 1
        self.prev_row = row
        self.cycle_inc(1)
    
    def increment_mac(self) -> None:
        self.mac_cnt += 1
    
    def increment_util(self) -> None:
        self.util_cnt += 1


def read_mem_to_buf(trace_list: TextIO,
    cycle: int,
    DRAM_ARRAY,
    ba: int,
    ro: int,
    co: int,
) -> object:
    gen_mem_tra(trace_list, cycle, ba, ro, co, 'READ')
    return mem_get(DRAM_ARRAY, ba, ro, co)

def write_buf_to_mem(trace_list: TextIO,
    cycle: int,
    DRAM_ARRAY,
    buff,
    ba: int,
    ro: int,
    co: int,
    idx = None,
) -> int:
    gen_mem_tra(trace_list, cycle, ba, ro, co, 'WRITE')
    mem_set(DRAM_ARRAY, buff, ba, ro, co, idx)

def place_ptrs(DRAM_ARRAY, ptr_list, bank, start_row):
    global DRAM_COLSZ, DRAM_NCOLS
    addr_ptr = 0
    col, row, ptr = 0, start_row, 0
    for i in range(len(ptr_list)):
        mem_set(DRAM_ARRAY, ptr_list[i], bank, row, col, ptr)
        addr_ptr += 1
        ptr = addr_ptr % DRAM_COLSZ
        col = (addr_ptr // DRAM_COLSZ) % DRAM_NCOLS
        row = (addr_ptr // DRAM_COLSZ) // DRAM_NCOLS + start_row

    return row if ptr==0 and col==0 else row+1

def place_nzs(DRAM_ARRAY, nz_list1, nz_list2, bank, start_row):
    global DRAM_COLSZ, DRAM_NCOLS
    col, row, ptr = 0, start_row, 0
    for i in range(len(nz_list1)):
        mem_set(DRAM_ARRAY, nz_list1[i], bank, row, col, ptr)
        mem_set(DRAM_ARRAY, nz_list2[i], bank, row, col+1, ptr)
        ptr += 1
        if ptr >= DRAM_COLSZ:
            col, ptr = col+2, 0
            if col >= DRAM_NCOLS:
                row, col = row+1, 0
    return row if ptr==0 and col==0 else row+1

def addr_gen(start_idx, end_idx, start_row):
    global DRAM_COLSZ, DRAM_NCOLS
    val_addr_list = []
    idx_addr_list = []
    start_idx = start_idx//DRAM_COLSZ
    end_idx = (end_idx-1)//DRAM_COLSZ
    for i in range(start_idx*2, (end_idx+1)*2, 2):
        val_row = start_row + i // DRAM_NCOLS
        idx_row = start_row + (i+1) // DRAM_NCOLS
        val_col = i % DRAM_NCOLS
        idx_col = (i+1) % DRAM_NCOLS
        val_addr_list.append([val_row, val_col])
        idx_addr_list.append([idx_row, idx_col])
    return val_addr_list, idx_addr_list


class preprocessing:
    def __init__(self, tiling_factor_m: int, tiling_factor_n: int, tau_m: int, tau_n: int, filename: str, bank: int, out_fldr: str) -> None:
        # Parse and store the input parameters
        self.tiling_factor_m = tiling_factor_m
        self.tiling_factor_n = tiling_factor_n
        self.tau_m = tau_m
        self.tau_n = tau_n
        self.filename = filename
        self.bank = bank
        self.out_fldr = out_fldr
        
        # Initialize DRAM array and other attributes
        self.trace_list: TextIO = None
        self.MKarr: np.ndarray
        self.KNarr: np.ndarray
        self.cpu_res: np.ndarray
        self.DRAM_ARRAY = np.zeros((DRAM_NBANKS, DRAM_NROWS, DRAM_NCOLS, DRAM_COLSZ), dtype=object)
        self.row_num: int
        self.ptr_rows_stn: list[int]
        self.ptr_rows_str: list[int]
        self.val_rows_stn: list[int]
        self.val_rows_str: list[int]
        self.stn_tiles = 1
        self.str_tiles = 1

    def process(self) -> None:
        print("\nDRAM_Configs:\nBANKS: {}\t ROWS: {}\t COLS: {}\t COLSZ: {}\n".format(DRAM_NBANKS, DRAM_NROWS, DRAM_NCOLS, DRAM_COLSZ))
        
        if self.filename.endswith('.mat'):
            print("Reading .mat file...")
            self.MKarr = read_mat(self.filename, True)
            self.KNarr = read_mat(self.filename, False).T
        elif self.filename.endswith('.mtx'):
            print("Reading .mtx file...")
            self.MKarr = read_mtx(self.filename)
            self.KNarr = read_mtx(self.filename).T
        
        Mdim, Ndim, Kdim = self.MKarr.shape[0], self.MKarr.shape[0], self.MKarr.shape[1] 
        MKnnz = np.count_nonzero(self.MKarr)
        KNnnz = np.count_nonzero(self.KNarr)

        MKsp = round((1 - MKnnz/(Mdim*Kdim))*100, 2)
        KNsp = round((1 - KNnnz/(Ndim*Kdim))*100, 2)

        print(f"Info: M={Mdim}\t N={Ndim}\t K={Kdim}\t MK_sparsity={MKsp}\t KN_sparsity={KNsp}\t MK_NNZ={MKnnz}\t KN_NNZ={KNnnz}\n")
        print(f"Tfm={self.tiling_factor_m}\t Tfn={self.tiling_factor_n}\t tau_m={self.tau_m}\t tau_n={self.tau_n}\t output_folder={self.out_fldr}\n")
        print("Initializing input arrays...")
        
        itr_stn = self.bank//self.tiling_factor_n
        itr_str = self.bank%self.tiling_factor_n
        
        self.MKarr = self.MKarr[itr_stn*math.ceil(Mdim/self.tiling_factor_m):min(Mdim, (itr_stn+1)*math.ceil(Mdim/self.tiling_factor_m)),:]
        self.KNarr = self.KNarr[:,itr_str*math.ceil(Ndim/self.tiling_factor_n):min(Ndim, (itr_str+1)*math.ceil(Ndim/self.tiling_factor_n))]

        print("Input matrix shapes: {} and {}".format(self.MKarr.shape, self.KNarr.shape))
        print('Input matrix nnzs: {} and {}'.format(np.count_nonzero(self.MKarr), np.count_nonzero(self.KNarr)))
        
        self.cpu_res = np.dot(self.MKarr, self.KNarr)
        print("Output matrix shape: {}".format(self.cpu_res.shape))
        
        if not os.path.exists(self.out_fldr):
            os.mkdir(self.out_fldr)
        
        self.trace_list = open(f"{self.out_fldr}/trace_real-{Mdim}-{MKsp}-{self.tau_m*self.tau_n*2}-{self.tiling_factor_m*self.tiling_factor_n}-{self.bank}.txt", 'w')
        
        # plt.clf()
        # plt.spy(MKarr, markersize=0.1)
        # plt.savefig(f"matrix_A{bank}.png")
        # plt.show()

        # plt.clf()
        # plt.spy(KNarr, markersize=0.1)
        # plt.savefig(f"matrix_B{bank}.png")
        # plt.show()
        # plt.clf()

        if self.tau_n > self.KNarr.shape[1]:
            old_tau = self.tau_n
            old_tau_m = self.tau_m
            OB_shape = self.tau_m*self.tau_n
            self.tau_n = int(2**(math.ceil(math.log2(self.KNarr.shape[1]))))
            self.tau_m = int(OB_shape/self.tau_n)
            print(f"tau values are adjusted according to KN tile size: ({old_tau_m} x {old_tau}) => ({self.tau_m} x {self.tau_n})\n")

        # the amount of DRAM rows needed to store 1 output row of output matrix
        self.row_num = math.ceil(self.KNarr.shape[1]/(DRAM_COLSZ*DRAM_NCOLS))

        # make sub-tiles for MK array
        pointers_stn = []
        values_stn = []
        indices_stn = []

        for i in range(0, self.MKarr.shape[0], self.tau_m):
            temparr = self.MKarr[i:min(self.MKarr.shape[0], self.tau_m+i), :]   # dense 2D array, temparr: sub-tile of size (tau_m, Kdim)
            vals, idxs, ptrs = compress_array_to_csc(temparr)
            values_stn.append(vals)
            indices_stn.append(idxs)
            pointers_stn.append(ptrs)
            temparr = []

        # make sub-tiles for KN array
        pointers_str = []
        values_str = []
        indices_str = []

        for i in range(0, self.KNarr.shape[1], self.tau_n):
            temparr = self.KNarr[:, i:min(self.KNarr.shape[1], self.tau_n+i)]
            vals, idxs, ptrs = compress_array_to_csr(temparr)
            values_str.append(vals)
            indices_str.append(idxs)
            pointers_str.append(ptrs)

        # Place the sub-tiles in DRAM
        self.ptr_rows_stn = [0]
        for i in range(len(pointers_stn)):
            self.ptr_rows_stn.append(place_ptrs(self.DRAM_ARRAY, pointers_stn[i], self.bank, self.ptr_rows_stn[-1])) # save DRAM start row idx

        self.ptr_rows_str = [self.ptr_rows_stn[-1]]
        for i in range(len(pointers_str)):
            self.ptr_rows_str.append(place_ptrs(self.DRAM_ARRAY, pointers_str[i], self.bank, self.ptr_rows_str[-1]))

        self.val_rows_stn = [self.ptr_rows_str[-1]]
        for i in range(len(values_stn)):
            self.val_rows_stn.append(place_nzs(self.DRAM_ARRAY, values_stn[i], indices_stn[i], self.bank, self.val_rows_stn[-1]))

        self.val_rows_str = [self.val_rows_stn[-1]]
        for i in range(len(values_str)):
            self.val_rows_str.append(place_nzs(self.DRAM_ARRAY, values_str[i], indices_str[i], self.bank, self.val_rows_str[-1]))

        return self


