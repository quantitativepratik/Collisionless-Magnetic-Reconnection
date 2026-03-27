#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <mpi.h>
#include <limits>
#include <stdexcept>
#include <cassert>
#include <string>
#include <fstream>
#include <sstream>
#include <iomanip>

struct WENOWeights {
    double alpha0;
    double alpha1;
    double alpha2;
};

std::vector<WENOWeights> precomputeWENOWeightsMPI(int num_weights);
void exchangeGhostCellsMPI(std::vector<std::vector<double>>&,
                            const std::string&, int, int, int, int);
void initializeElectricFields(std::vector<std::vector<double>>&,
                               std::vector<std::vector<double>>&, int, int);
void initializeFluids();
void initializeParticles();
void initializeElectronFields();

const double MU_0  = 4 * M_PI * 1e-7;
const double QE    = 1.6e-19;
const double ME    = 9.11e-31;
const double EPS_0 = 8.85e-12;
const double B0    = 5.0e-9;
const double MI    = 1.67e-27;
const double QI    = 1.6e-19;
const double GAMMA = 5.0 / 3.0;
const double k_B   = 1.38e-23;
const double TOTAL_SIMULATION_TIME = 100.0;
const int    DIAGNOSTIC_INTERVAL   = 100;
const int    MONITOR_INTERVAL      = 100;

// Domain parameters
const int    NX  = 192;
const int    NY  = 192;
const double DX  = 1.0;
const double DY  = 1.0;
const double DT  = 0.01;
const int    NUM_TIMESTEPS  = 1000;
const int    multigrid_levels =
    static_cast<int>(std::log2(std::min(NX, NY))) - 1;

int    px       = 4;
int    py       = 4;
int    local_NX = NX / px;   
int    local_NY = NY / py;

const double injection_area = NX * DY;

// THEMIS/MMS, 17 March 2015 data
const double Egsm_x_1   = -103.52e-3;
const double Egsm_y_1   =   -3.53e-3;
const double density_1  =   6.675e6;

const double MIN_SOLAR_WIND_DENSITY =  2.76e6;
const double MAX_SOLAR_WIND_DENSITY = 32.87e6;
const double AVG_SOLAR_WIND_DENSITY = 13e6;
const double MIN_SOLAR_WIND_SPEED   = 396.5e3;
const double MAX_SOLAR_WIND_SPEED   = 640.0e3;
const double AVG_SOLAR_WIND_SPEED   = 525e3;

const double inflow_temperature          = 264.31;
const double inflow_magnetic_field_x     = -5.768013e-9;
const double inflow_magnetic_field_y     =  5.463308e-9;
const double inflow_magnetic_field_z     = -12.34e-9;
const double inflow_electron_temperature = 54090.38;
const double inflow_electron_density     = 1.77824677e-05 * 1e6;
const double inflow_electron_velocity_x  = -17203.45e3;
const double inflow_electron_velocity_y  =   1169.93e3;

const int GHOST_CELLS = 2;

double smoothDivergence(double velocity_div) {
    return 0.9 * velocity_div;
}

int rank, size;
int start_x, end_x;

//  Field arrays
std::vector<std::vector<double>> Ex, Ey, Bz, Bx, By, Jx, Jy, Jz;
std::vector<std::vector<double>> dPhi_dx, dPhi_dy;
std::vector<std::vector<double>> electron_velocity_x, electron_velocity_y, electron_pressure;
std::vector<double> electric_energy_history, magnetic_energy_history,
                    kinetic_energy_history,  thermal_energy_history,
                    total_energy_history;
std::vector<std::vector<double>> ion_density, ion_velocity_x, ion_velocity_y, ion_pressure;
std::vector<std::vector<double>> particle_positions, particle_velocities;
std::vector<std::vector<double>> divergence(local_NX, std::vector<double>(NY));
std::vector<std::vector<double>> smoothed_divergence(local_NX, std::vector<double>(NY));
std::vector<std::vector<double>> field_x(local_NX, std::vector<double>(NY));
std::vector<std::vector<double>> field_y(local_NX, std::vector<double>(NY));
std::vector<std::vector<double>> phi(local_NX, std::vector<double>(NY));

// Staggered fields
std::vector<std::vector<double>> Ex_staggered;
std::vector<std::vector<double>> Ey_staggered;
std::vector<std::vector<double>> Bx_staggered;
std::vector<std::vector<double>> By_staggered;
std::vector<std::vector<double>> Bz_centered;
std::vector<std::vector<double>> Jx_staggered;
std::vector<std::vector<double>> Jy_staggered;
std::vector<std::vector<double>> Jz_centered;

// Cell-centred plasma
std::vector<std::vector<double>> ion_density_centered;
std::vector<std::vector<double>> electron_pressure_centered;
std::vector<std::vector<double>> electron_velocity_x_centered;
std::vector<std::vector<double>> electron_velocity_y_centered;
std::vector<std::vector<double>> ion_velocity_x_centered;
std::vector<std::vector<double>> ion_velocity_y_centered;
std::vector<std::vector<double>> ion_pressure_centered;

std::vector<std::vector<double>> divergence_centered(
    local_NX, std::vector<double>(local_NY + 2 * GHOST_CELLS, 0.0));
std::vector<std::vector<double>> smoothed_divergence_centered(
    local_NX, std::vector<double>(local_NY + 2 * GHOST_CELLS, 0.0));
std::vector<std::vector<double>> phi_centered;

void printDataMPI(const std::vector<std::vector<double>>& field, int timestep) {
    if (timestep % 100 != 0) return;

    std::vector<double> local_flat;
    for (const auto& row : field)
        local_flat.insert(local_flat.end(), row.begin(), row.end());

    int local_size = static_cast<int>(local_flat.size());
    std::vector<int> recv_counts(size, 0);
    std::vector<int> displacements(size, 0);

    MPI_Gather(&local_size, 1, MPI_INT,
               recv_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<double> global_flat;
    if (rank == 0) {
        for (int i = 1; i < size; ++i)
            displacements[i] = displacements[i-1] + recv_counts[i-1];
        global_flat.resize(
            std::accumulate(recv_counts.begin(), recv_counts.end(), 0));
    }

    MPI_Gatherv(local_flat.data(), local_size, MPI_DOUBLE,
                global_flat.data(), recv_counts.data(),
                displacements.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::cout << "Timestep: " << timestep << ", Field Data:\n";
        int idx = 0;
        for (int i = 0; i < NX; ++i) {
            for (int j = 0; j < NY; ++j)
                std::cout << global_flat[idx++] << " ";
            std::cout << "\n";
        }
    }
}

void initializeMPI() {
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (px * py != size) {
        if (rank == 0)
            std::cerr << "Error: px*py (" << px*py
                      << ") != MPI size (" << size << ")\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (NX % px != 0 || NY % py != 0) {
        if (rank == 0)
            std::cerr << "Error: NX/NY not divisible by px/py\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int subdomain_NX = NX / px;
    int subdomain_NY = NY / py;

    if (2 * GHOST_CELLS >= subdomain_NX || 2 * GHOST_CELLS >= subdomain_NY) {
        if (rank == 0)
            std::cerr << "Error: GHOST_CELLS too large for subdomain\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    local_NX = subdomain_NX + 2 * GHOST_CELLS;
    local_NY = subdomain_NY + 2 * GHOST_CELLS;

    MPI_Bcast(&local_NX, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&local_NY, 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::cout << "Rank " << rank << ": local_NX=" << local_NX
              << " local_NY=" << local_NY << "\n";

    try {
        Ex_staggered.assign(local_NX + 1, std::vector<double>(local_NY, 0.0));
        Ey_staggered.assign(local_NX,     std::vector<double>(local_NY + 1, 0.0));
        Bx_staggered.assign(local_NX + 1, std::vector<double>(local_NY, 0.0));
        By_staggered.assign(local_NX,     std::vector<double>(local_NY + 1, 0.0));
        Bz_centered .assign(local_NX,     std::vector<double>(local_NY, 0.0));
        Jx_staggered.assign(local_NX + 1, std::vector<double>(local_NY, 0.0));
        Jy_staggered.assign(local_NX,     std::vector<double>(local_NY + 1, 0.0));
        Jz_centered .assign(local_NX,     std::vector<double>(local_NY, 0.0));
        ion_density_centered        .assign(local_NX, std::vector<double>(local_NY + 2 * GHOST_CELLS, 0.0));
        electron_pressure_centered  .assign(local_NX, std::vector<double>(local_NY + 2 * GHOST_CELLS, 0.0));
        ion_velocity_x_centered     .assign(local_NX, std::vector<double>(local_NY + 2 * GHOST_CELLS, 0.0));
        ion_velocity_y_centered     .assign(local_NX, std::vector<double>(local_NY + 2 * GHOST_CELLS, 0.0));
    } catch (const std::bad_alloc& e) {
        std::cerr << "Rank " << rank << ": alloc failed: " << e.what() << "\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    std::cout << "Rank " << rank << ": MPI init OK.\n";
}

void exchangeGhostCellsMPI(
    std::vector<std::vector<double>>& field,
    const std::string& field_type,
    int local_NX, int local_NY,
    int rank, int size)
{
    assert(!field.empty() && !field[0].empty());

    int rows = static_cast<int>(field.size());
    int cols = static_cast<int>(field[0].size());

    if (rows < 2 * GHOST_CELLS || cols < 2 * GHOST_CELLS) {
        if (rank == 0)
            std::cerr << "Error: field too small for ghost exchange: "
                      << field_type << "\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int prev_rank = (rank == 0)      ? MPI_PROC_NULL : rank - 1;
    int next_rank = (rank == size-1) ? MPI_PROC_NULL : rank + 1;

    
    std::vector<double> send_l(cols), recv_l(cols);
    std::vector<double> send_r(cols), recv_r(cols);

    send_l = field[GHOST_CELLS];
    send_r = field[rows - GHOST_CELLS - 1];

    MPI_Sendrecv(send_l.data(), cols, MPI_DOUBLE, prev_rank, 0,
                 recv_r.data(), cols, MPI_DOUBLE, next_rank, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(send_r.data(), cols, MPI_DOUBLE, next_rank, 1,
                 recv_l.data(), cols, MPI_DOUBLE, prev_rank, 1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    if (prev_rank != MPI_PROC_NULL) field[0]        = recv_l;
    if (next_rank != MPI_PROC_NULL) field[rows - 1] = recv_r;

    int prev_rank_y = (rank < px)           ? MPI_PROC_NULL : rank - px;
    int next_rank_y = (rank >= size - px)   ? MPI_PROC_NULL : rank + px;

    std::vector<double> sc_top(rows), rc_top(rows);
    std::vector<double> sc_bot(rows), rc_bot(rows);
    for (int i = 0; i < rows; ++i) {
        sc_top[i] = field[i][GHOST_CELLS];
        sc_bot[i] = field[i][cols - GHOST_CELLS - 1];
    }

    MPI_Sendrecv(sc_top.data(), rows, MPI_DOUBLE, prev_rank_y, 2,
                 rc_bot.data(), rows, MPI_DOUBLE, next_rank_y, 2,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(sc_bot.data(), rows, MPI_DOUBLE, next_rank_y, 3,
                 rc_top.data(), rows, MPI_DOUBLE, prev_rank_y, 3,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    if (prev_rank_y != MPI_PROC_NULL)
        for (int i = 0; i < rows; ++i) field[i][0]        = rc_top[i];
    if (next_rank_y != MPI_PROC_NULL)
        for (int i = 0; i < rows; ++i) field[i][cols - 1] = rc_bot[i];

    if (rank == 0)
        std::cout << "Ghost exchange done: " << field_type << "\n";
}

void exchangeGhostCellsBatchMPI(
    std::vector<std::vector<std::vector<double>>>& fields,
    const std::vector<std::string>& field_types,
    int local_NX, int local_NY,
    int rank, int size)
{
    assert(fields.size() == field_types.size());
    for (size_t k = 0; k < fields.size(); ++k)
        exchangeGhostCellsMPI(fields[k], field_types[k],
                              local_NX, local_NY, rank, size);

    if (rank == 0)
        std::cout << "Batch ghost exchange complete.\n";
}

void exchangeGhostCellsMPIAsync(
    std::vector<std::vector<double>>& field,
    const std::string& field_type,
    int lNX, int lNY, int rank, int size,
    MPI_Request* /*requests*/)
{
    exchangeGhostCellsMPI(field, field_type, lNX, lNY, rank, size);
}

void waitForCommunication(MPI_Request* /*requests*/) {
    
}

std::vector<std::vector<double>> computeDivergenceMPI(
    const std::vector<std::vector<double>>& field_x,
    const std::vector<std::vector<double>>& field_y,
    bool return_global = false)
{
    std::vector<std::vector<double>> local_div(
        local_NX, std::vector<double>(local_NY + 2 * GHOST_CELLS, 0.0));

    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i) {
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j) {
            double dEx_dx = (field_x[i+1][j] - field_x[i-1][j]) / (2.0 * DX);
            double dEy_dy = (field_y[i][j+1] - field_y[i][j-1]) / (2.0 * DY);
            local_div[i][j] = dEx_dx + dEy_dy;
        }
    }

    exchangeGhostCellsMPI(local_div, "divergence", local_NX, local_NY, rank, size);

    if (return_global && rank == 0) {
        int sub_NX = NX / px;
        int sub_NY = NY / py;
        int local_interior = sub_NX * sub_NY;

        std::vector<double> flat_local(local_interior, 0.0);
        int idx = 0;
        for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i)
            for (int j = GHOST_CELLS; j < local_NY - GHOST_CELLS; ++j)
                flat_local[idx++] = local_div[i][j];

        std::vector<int>    recv_counts(size, local_interior);
        std::vector<int>    displs(size);
        for (int r = 0; r < size; ++r) displs[r] = r * local_interior;
        std::vector<double> flat_global(NX * NY, 0.0);

        MPI_Gatherv(flat_local.data(), local_interior, MPI_DOUBLE,
                    flat_global.data(), recv_counts.data(),
                    displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        std::vector<std::vector<double>> global_div(NX, std::vector<double>(NY, 0.0));
        for (int r = 0; r < size; ++r) {
            int gx0 = (r % px) * sub_NX;
            int gy0 = (r / px) * sub_NY;
            int base = r * local_interior;
            for (int i = 0; i < sub_NX; ++i)
                for (int j = 0; j < sub_NY; ++j)
                    global_div[gx0+i][gy0+j] =
                        flat_global[base + i*sub_NY + j];
        }
        return global_div;
    }

    return local_div;
}

std::vector<std::vector<double>> restrictGridMPI(
    const std::vector<std::vector<double>>& fine_grid,
    int local_NX, int local_NY,
    const std::string& field_type,
    int rank, int size)
{
    int lc_NX = (local_NX - 2*GHOST_CELLS)/2 + 2*GHOST_CELLS;
    int lc_NY = (local_NY - 2*GHOST_CELLS)/2 + 2*GHOST_CELLS;
    std::vector<std::vector<double>> coarse(lc_NX, std::vector<double>(lc_NY, 0.0));

    for (int i = GHOST_CELLS; i < lc_NX - GHOST_CELLS; ++i) {
        for (int j = GHOST_CELLS; j < lc_NY - GHOST_CELLS; ++j) {
            int fi = 2*(i - GHOST_CELLS) + GHOST_CELLS;
            int fj = 2*(j - GHOST_CELLS) + GHOST_CELLS;

            double center   = fine_grid[fi][fj];
            double x_nbrs   = 0.0, y_nbrs = 0.0, diag_nbrs = 0.0;

            if (fi+1 < local_NX - GHOST_CELLS) x_nbrs += fine_grid[fi+1][fj];
            if (fi-1 >= GHOST_CELLS)            x_nbrs += fine_grid[fi-1][fj];
            if (fj+1 < local_NY + 2*GHOST_CELLS) y_nbrs += fine_grid[fi][fj+1];
            if (fj-1 >= GHOST_CELLS)              y_nbrs += fine_grid[fi][fj-1];

            if (fi+1 < local_NX-GHOST_CELLS && fj+1 < local_NY+2*GHOST_CELLS) diag_nbrs += fine_grid[fi+1][fj+1];
            if (fi+1 < local_NX-GHOST_CELLS && fj-1 >= GHOST_CELLS)           diag_nbrs += fine_grid[fi+1][fj-1];
            if (fi-1 >= GHOST_CELLS         && fj+1 < local_NY+2*GHOST_CELLS) diag_nbrs += fine_grid[fi-1][fj+1];
            if (fi-1 >= GHOST_CELLS         && fj-1 >= GHOST_CELLS)           diag_nbrs += fine_grid[fi-1][fj-1];

            coarse[i][j] = 0.25*center + 0.125*(x_nbrs+y_nbrs) + 0.0625*diag_nbrs;
        }
    }

    exchangeGhostCellsMPI(coarse, field_type, local_NX/2, local_NY/2, rank, size);
    if (rank == 0) std::cout << "Restriction complete: " << field_type << "\n";
    return coarse;
}

void prolongateGridMPI(
    const std::vector<std::vector<double>>& coarse,
    std::vector<std::vector<double>>& fine,
    int local_NX, int local_NY,
    const std::string& field_type,
    int rank, int size)
{
    int lc_NX = (local_NX - 2*GHOST_CELLS)/2 + 2*GHOST_CELLS;
    int lc_NY = (local_NY - 2*GHOST_CELLS)/2 + 2*GHOST_CELLS;

    for (int i = GHOST_CELLS; i < lc_NX - GHOST_CELLS; ++i) {
        for (int j = GHOST_CELLS; j < lc_NY - GHOST_CELLS; ++j) {
            int fi = 2*(i - GHOST_CELLS) + GHOST_CELLS;
            int fj = 2*(j - GHOST_CELLS) + GHOST_CELLS;

            fine[fi][fj] = coarse[i][j];
            if (fi+1 < local_NX - GHOST_CELLS)
                fine[fi+1][fj] = 0.5*(coarse[i][j] + coarse[i+1][j]);
            if (fj+1 < local_NY + GHOST_CELLS)
                fine[fi][fj+1] = 0.5*(coarse[i][j] + coarse[i][j+1]);
            if (fi+1 < local_NX-GHOST_CELLS && fj+1 < local_NY+GHOST_CELLS)
                fine[fi+1][fj+1] = 0.25*(coarse[i][j]+coarse[i+1][j]
                                         +coarse[i][j+1]+coarse[i+1][j+1]);
        }
    }

    exchangeGhostCellsMPI(fine, field_type, local_NX, local_NY, rank, size);
    if (rank == 0) std::cout << "Prolongation complete: " << field_type << "\n";
}

void gaussSeidelRelaxationMPI(
    std::vector<std::vector<double>>& grid,
    const std::vector<std::vector<double>>& rhs,
    int local_NX, int local_NY,
    const std::string& field_type,
    int rank, int size, int iterations)
{
    for (int iter = 0; iter < iterations; ++iter) {
        exchangeGhostCellsMPI(grid, field_type, local_NX, local_NY, rank, size);
        for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i)
            for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j)
                grid[i][j] = 0.25*(rhs[i][j]
                    + grid[i+1][j] + grid[i-1][j]
                    + grid[i][j+1] + grid[i][j-1]);
    }
}

std::vector<std::vector<double>> solvePoissonMultigridMPI(
    const std::vector<std::vector<double>>& rhs,
    int local_NX, int local_NY, int levels,
    const std::string& field_type,
    int rank, int size)
{
    if ((local_NX-2*GHOST_CELLS) % (1<<levels) != 0 ||
        (local_NY-2*GHOST_CELLS) % (1<<levels) != 0) {
        if (rank == 0)
            std::cerr << "Grid dims incompatible with multigrid levels\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    std::vector<std::vector<double>> sol(local_NX,
        std::vector<double>(local_NY + 2*GHOST_CELLS, 0.0));

    if (levels == 1 || (local_NX-2*GHOST_CELLS == 2 && local_NY-2*GHOST_CELLS == 2)) {
        gaussSeidelRelaxationMPI(sol, rhs, local_NX, local_NY, field_type, rank, size, 10);
        return sol;
    }

    gaussSeidelRelaxationMPI(sol, rhs, local_NX, local_NY, field_type, rank, size, 5);
    exchangeGhostCellsMPI(sol, field_type, local_NX, local_NY, rank, size);

    std::vector<std::vector<double>> residual(local_NX,
        std::vector<double>(local_NY + 2*GHOST_CELLS, 0.0));
    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j)
            residual[i][j] = rhs[i][j] - (4*sol[i][j]
                - sol[i+1][j] - sol[i-1][j]
                - sol[i][j+1] - sol[i][j-1]);

    auto coarse_r = restrictGridMPI(residual, local_NX, local_NY, field_type, rank, size);
    auto coarse_s = solvePoissonMultigridMPI(coarse_r, local_NX/2, local_NY/2,
                                             levels-1, field_type, rank, size);
    prolongateGridMPI(coarse_s, sol, local_NX, local_NY, field_type, rank, size);
    exchangeGhostCellsMPI(sol, field_type, local_NX, local_NY, rank, size);
    gaussSeidelRelaxationMPI(sol, rhs, local_NX, local_NY, field_type, rank, size, 5);
    return sol;
}

void initializeDomain() {
    std::cout << "Domain: NX=" << NX << " NY=" << NY << "\n";
}

void initializeMagneticField(
    std::vector<std::vector<double>>& Bx_staggered,
    std::vector<std::vector<double>>& By_staggered,
    std::vector<std::vector<double>>& Bz_centered)
{
    double dipole_moment = 8.0e15;
    double dipole_x = NX * DX / 2.0;
    double dipole_y = NY * DY / 2.0;

    int start_x_index = (rank % px) * (NX / px);
    int start_y_index = (rank / px) * (NY / py);

    for (int i = 0; i < static_cast<int>(Bx_staggered.size()); ++i) {
        for (int j = 0; j < static_cast<int>(Bx_staggered[0].size()); ++j) {
            double x = start_x_index*DX + (i - GHOST_CELLS + 0.5)*DX;
            double y = start_y_index*DY + (j - GHOST_CELLS)*DY;
            double dx = x - dipole_x, dy = y - dipole_y;
            double r  = std::max(std::sqrt(dx*dx + dy*dy), 1e-6);
            Bx_staggered[i][j] = -dipole_moment * 3.0*dx*dy / std::pow(r, 5);
        }
    }

    for (int i = 0; i < static_cast<int>(By_staggered.size()); ++i) {
        for (int j = 0; j < static_cast<int>(By_staggered[0].size()); ++j) {
            double x = start_x_index*DX + (i - GHOST_CELLS)*DX;
            double y = start_y_index*DY + (j - GHOST_CELLS + 0.5)*DY;
            double dx = x - dipole_x, dy = y - dipole_y;
            double r  = std::max(std::sqrt(dx*dx + dy*dy), 1e-6);
            // FIX 4: By = mu * (2*dy^2 - dx^2) / r^5  (was /r^4 originally)
            By_staggered[i][j] = dipole_moment * (2.0*dy*dy - dx*dx) / std::pow(r, 5);
        }
    }

    for (auto& row : Bz_centered) std::fill(row.begin(), row.end(), 0.0);

    for (int i = 0; i < static_cast<int>(Bx_staggered.size()); ++i)
        for (int j = 0; j < static_cast<int>(Bx_staggered[0].size()); ++j) {
            double x = start_x_index*DX + (i - GHOST_CELLS + 0.5)*DX;
            if (x < NX*DX/4.0) Bx_staggered[i][j] += inflow_magnetic_field_x;
        }

    for (int i = 0; i < static_cast<int>(By_staggered.size()); ++i)
        for (int j = 0; j < static_cast<int>(By_staggered[0].size()); ++j) {
            double x = start_x_index*DX + (i - GHOST_CELLS)*DX;
            if (x < NX*DX/4.0) By_staggered[i][j] += inflow_magnetic_field_y;
        }

    std::cout << "Rank " << rank << ": B-field initialised.\n";
}

void initializePlasmaProperties(
    std::vector<std::vector<double>>& ion_density_centered,
    std::vector<std::vector<double>>& ion_velocity_x_centered,
    std::vector<std::vector<double>>& ion_velocity_y_centered,
    std::vector<std::vector<double>>& electron_pressure_centered)
{
    int start_x_index = (rank % px) * (NX / px);

    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j) {
            int gi = start_x_index + (i - GHOST_CELLS);
            if (gi < NX/4) {
                ion_density_centered    [i][j] = inflow_electron_density;
                ion_velocity_x_centered [i][j] = inflow_electron_velocity_x;
                ion_velocity_y_centered [i][j] = inflow_electron_velocity_y;
                electron_pressure_centered[i][j] = k_B * inflow_electron_density
                                                       * inflow_electron_temperature;
            } else {
                ion_density_centered    [i][j] = density_1;
                ion_velocity_x_centered [i][j] = 0.0;
                ion_velocity_y_centered [i][j] = 0.0;
                electron_pressure_centered[i][j] = density_1 * k_B * 264.31;
            }
        }

    std::cout << "Rank " << rank << ": plasma properties initialised.\n";
}

void initializeCurrentSheet(
    std::vector<std::vector<double>>& Jx_staggered,
    std::vector<std::vector<double>>& Jy_staggered,
    int local_NX, int local_NY, int rank,
    double CURRENT_SHEET_Y, double CURRENT_SHEET_WIDTH)
{
    int start_y_index = (rank / px) * (NY / py);

    for (int i = 0; i < local_NX + 1; ++i)
        for (int j = 0; j < local_NY + 2*GHOST_CELLS; ++j) {
            double y = start_y_index*DY + (j - GHOST_CELLS)*DY;
            if (std::abs(y - CURRENT_SHEET_Y) < CURRENT_SHEET_WIDTH/2.0)
                if (i < static_cast<int>(Jx_staggered.size()) &&
                    j < static_cast<int>(Jx_staggered[i].size()))
                    Jx_staggered[i][j] = 1.0e-6;
        }

    for (int i = 0; i < local_NX; ++i)
        for (int j = 0; j < local_NY + 2*GHOST_CELLS + 1; ++j) {
            double y = start_y_index*DY + (j - GHOST_CELLS + 0.5)*DY;
            if (std::abs(y - CURRENT_SHEET_Y) < CURRENT_SHEET_WIDTH/2.0)
                if (i < static_cast<int>(Jy_staggered.size()) &&
                    j < static_cast<int>(Jy_staggered[i].size()))
                    Jy_staggered[i][j] = -1.0e-6;
        }

    std::cout << "Rank " << rank << ": current sheet initialised.\n";
}

void applyStaggeredBoundaryConditionsMPI(
    std::vector<std::vector<double>>& Bx_staggered,
    std::vector<std::vector<double>>& By_staggered,
    std::vector<std::vector<double>>& Bz_centered,
    std::vector<std::vector<double>>& Ex_staggered,
    std::vector<std::vector<double>>& Ey_staggered,
    std::vector<std::vector<double>>& ion_density_centered,
    std::vector<std::vector<double>>& ion_velocity_x_centered,
    std::vector<std::vector<double>>& ion_velocity_y_centered,
    int local_NX, int local_NY, int rank, int size)
{
    // ---- Inflow (left boundary, rank column 0) ----
    if (rank % px == 0) {
        initializeElectricFields(Ex_staggered, Ey_staggered, local_NX, local_NY);
        initializeFluids();
        initializeParticles();
        initializeElectronFields();

        for (int j = 0; j < local_NY; ++j)
            for (int gc = 0; gc < GHOST_CELLS; ++gc) {
                int i = GHOST_CELLS - 1 - gc;
                if (i < 0) continue;
                if (i < static_cast<int>(Bx_staggered.size()) && j < static_cast<int>(Bx_staggered[i].size()))
                    Bx_staggered[i][j] = inflow_magnetic_field_x;
                if (i < static_cast<int>(By_staggered.size()) && j < static_cast<int>(By_staggered[i].size()))
                    By_staggered[i][j] = inflow_magnetic_field_y;
                if (i < static_cast<int>(Bz_centered.size()) && j < static_cast<int>(Bz_centered[i].size()))
                    Bz_centered[i][j] = inflow_magnetic_field_z;
                if (i < static_cast<int>(Ex_staggered.size()) && j < static_cast<int>(Ex_staggered[i].size()))
                    Ex_staggered[i][j] = Egsm_x_1;
                if (i < static_cast<int>(Ey_staggered.size()) && j < static_cast<int>(Ey_staggered[i].size()))
                    Ey_staggered[i][j] = Egsm_y_1;
                if (i < static_cast<int>(ion_density_centered.size()) && j < static_cast<int>(ion_density_centered[i].size()))
                    ion_density_centered[i][j] = inflow_electron_density;
                if (i < static_cast<int>(ion_velocity_x_centered.size()) && j < static_cast<int>(ion_velocity_x_centered[i].size()))
                    ion_velocity_x_centered[i][j] = inflow_electron_velocity_x;
                if (i < static_cast<int>(ion_velocity_y_centered.size()) && j < static_cast<int>(ion_velocity_y_centered[i].size()))
                    ion_velocity_y_centered[i][j] = inflow_electron_velocity_y;
            }
    }

    for (int j = 0; j < local_NY; ++j)
        for (int gc = 1; gc <= GHOST_CELLS; ++gc) {
            int i = local_NX - 1;
            int ig = i + gc;
           
            int i1 = std::min(i,   static_cast<int>(Bx_staggered.size())-1);
            int i2 = std::max(i-1, 0);
            int i3 = std::max(i-2, 0);
            int i4 = std::max(i-3, 0);
            if (ig < static_cast<int>(Bx_staggered.size()) && j < static_cast<int>(Bx_staggered[ig].size()))
                Bx_staggered[ig][j] = 4*Bx_staggered[i1][j] - 6*Bx_staggered[i2][j]
                                     +4*Bx_staggered[i3][j] -   Bx_staggered[i4][j];
            if (ig < static_cast<int>(Bz_centered.size()) && j < static_cast<int>(Bz_centered[ig].size()))
                Bz_centered[ig][j]  = 4*Bz_centered[i1][j]  - 6*Bz_centered[i2][j]
                                     +4*Bz_centered[i3][j]  -   Bz_centered[i4][j];
            if (ig < static_cast<int>(Ex_staggered.size()) && j < static_cast<int>(Ex_staggered[ig].size()))
                Ex_staggered[ig][j] = 4*Ex_staggered[i1][j] - 6*Ex_staggered[i2][j]
                                     +4*Ex_staggered[i3][j] -   Ex_staggered[i4][j];
            if (ig < static_cast<int>(ion_velocity_x_centered.size()) && j < static_cast<int>(ion_velocity_x_centered[ig].size()))
                ion_velocity_x_centered[ig][j] =
                    4*ion_velocity_x_centered[i1][j] - 6*ion_velocity_x_centered[i2][j]
                   +4*ion_velocity_x_centered[i3][j] -   ion_velocity_x_centered[i4][j];
        }

    for (int i = 0; i < local_NX; ++i)
        for (int gc = 1; gc <= GHOST_CELLS; ++gc) {
            int j  = local_NY - 1;
            int jg = j + gc;
            int j1 = std::min(j,   static_cast<int>(By_staggered[0].size())-1);
            int j2 = std::max(j-1, 0);
            int j3 = std::max(j-2, 0);
            int j4 = std::max(j-3, 0);
            if (i < static_cast<int>(By_staggered.size()) && jg < static_cast<int>(By_staggered[i].size()))
                By_staggered[i][jg] = 4*By_staggered[i][j1] - 6*By_staggered[i][j2]
                                     +4*By_staggered[i][j3] -   By_staggered[i][j4];
            if (i < static_cast<int>(Ey_staggered.size()) && jg < static_cast<int>(Ey_staggered[i].size()))
                Ey_staggered[i][jg] = 4*Ey_staggered[i][j1] - 6*Ey_staggered[i][j2]
                                     +4*Ey_staggered[i][j3] -   Ey_staggered[i][j4];
        }

    for (int i = 0; i < local_NX; ++i)
        for (int gc = 0; gc < GHOST_CELLS; ++gc) {
            int jg = GHOST_CELLS - 1 - gc;  // 1, 0
            int j0 = GHOST_CELLS;            
            int j1 = std::min(j0+1, static_cast<int>(By_staggered[0].size())-1);
            int j2 = std::min(j0+2, static_cast<int>(By_staggered[0].size())-1);
            int j3 = std::min(j0+3, static_cast<int>(By_staggered[0].size())-1);
            if (jg >= 0 && i < static_cast<int>(By_staggered.size()) &&
                jg < static_cast<int>(By_staggered[i].size()))
                By_staggered[i][jg] = 4*By_staggered[i][j0] - 6*By_staggered[i][j1]
                                     +4*By_staggered[i][j2] -   By_staggered[i][j3];
            if (jg >= 0 && i < static_cast<int>(Ey_staggered.size()) &&
                jg < static_cast<int>(Ey_staggered[i].size()))
                Ey_staggered[i][jg] = 4*Ey_staggered[i][j0] - 6*Ey_staggered[i][j1]
                                     +4*Ey_staggered[i][j2] -   Ey_staggered[i][j3];
        }

    // Ghost-cell MPI communication (using Sendrecv to avoid request count bugs)
    int prev_rank = (rank == 0)      ? MPI_PROC_NULL : rank - 1;
    int next_rank = (rank == size-1) ? MPI_PROC_NULL : rank + 1;

    // Pack/unpack helper lambdas (send one column j from a 2-D array)
    auto sendCol = [&](const std::vector<std::vector<double>>& A, int j) {
        std::vector<double> buf(A.size());
        for (size_t r = 0; r < A.size(); ++r) buf[r] = A[r][j];
        return buf;
    };
    auto recvCol = [&](std::vector<std::vector<double>>& A, int j,
                       const std::vector<double>& buf) {
        for (size_t r = 0; r < A.size() && r < buf.size(); ++r)
            A[r][j] = buf[r];
    };

    // Exchange Bz_centered rows (x-direction)
    {
        int cols = static_cast<int>(Bz_centered[0].size());
        std::vector<double> sl = Bz_centered[GHOST_CELLS];
        std::vector<double> sr = Bz_centered[local_NX - GHOST_CELLS - 1];
        std::vector<double> rl(cols, 0.0), rr(cols, 0.0);
        MPI_Sendrecv(sl.data(), cols, MPI_DOUBLE, prev_rank, 100,
                     rr.data(), cols, MPI_DOUBLE, next_rank, 100,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(sr.data(), cols, MPI_DOUBLE, next_rank, 101,
                     rl.data(), cols, MPI_DOUBLE, prev_rank, 101,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (prev_rank != MPI_PROC_NULL) Bz_centered[0]        = rl;
        if (next_rank != MPI_PROC_NULL) Bz_centered[local_NX-1]= rr;
    }
}

void initializeCTGridStructure(int local_NX, int local_NY) {
    if (local_NX <= 0 || local_NY <= 0) {
        std::cerr << "Rank " << rank << ": invalid dims in initializeCTGridStructure\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    Ex_staggered.resize(local_NX+1, std::vector<double>(local_NY+2*GHOST_CELLS, 0.0));
    Ey_staggered.resize(local_NX,   std::vector<double>(local_NY+2*GHOST_CELLS+1, 0.0));
    Bx_staggered.resize(local_NX+1, std::vector<double>(local_NY+2*GHOST_CELLS, 0.0));
    By_staggered.resize(local_NX,   std::vector<double>(local_NY+2*GHOST_CELLS+1, 0.0));
    Bz_centered .resize(local_NX,   std::vector<double>(local_NY+2*GHOST_CELLS, 0.0));

    ion_density_centered        .resize(local_NX, std::vector<double>(local_NY+2*GHOST_CELLS, 0.0));
    ion_pressure_centered       .resize(local_NX, std::vector<double>(local_NY+2*GHOST_CELLS, 0.0));
    ion_velocity_x_centered     .resize(local_NX, std::vector<double>(local_NY+2*GHOST_CELLS, 0.0));
    ion_velocity_y_centered     .resize(local_NX, std::vector<double>(local_NY+2*GHOST_CELLS, 0.0));
    electron_velocity_x_centered.resize(local_NX, std::vector<double>(local_NY+2*GHOST_CELLS, 0.0));
    electron_velocity_y_centered.resize(local_NX, std::vector<double>(local_NY+2*GHOST_CELLS, 0.0));
    electron_pressure_centered  .resize(local_NX, std::vector<double>(local_NY+2*GHOST_CELLS, 0.0));

    assert(ion_density_centered.size()    == static_cast<size_t>(local_NX));
    assert(ion_density_centered[0].size() == static_cast<size_t>(local_NY+2*GHOST_CELLS));
    std::cout << "Rank " << rank << ": grid structure allocated.\n";
}

void initializeStaggeredFields(
    std::vector<std::vector<double>>& Bx_staggered,
    std::vector<std::vector<double>>& By_staggered,
    std::vector<std::vector<double>>& Bz_centered,
    int local_NX, int local_NY, int rank,
    double CURRENT_SHEET_Y, double CURRENT_SHEET_THICKNESS,
    double B0, double dipole_cx, double dipole_cy, double dipole_moment)
{
    if (Bx_staggered.empty() || By_staggered.empty() || Bz_centered.empty()) {
        std::cerr << "Error: empty B arrays on rank " << rank << "\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int sx = (rank % px) * (NX / px);
    int sy = (rank / px) * (NY / py);

    for (int i = 0; i < static_cast<int>(Bx_staggered.size()); ++i)
        for (int j = 0; j < static_cast<int>(Bx_staggered[0].size()); ++j) {
            double gx = (sx + (i - GHOST_CELLS + 0.5)) * DX;
            double gy = (sy + (j - GHOST_CELLS)) * DY;
            if (gx < 0 || gx > NX*DX || gy < 0 || gy > NY*DY) continue;

            double dx = gx - dipole_cx, dy = gy - dipole_cy;
            double r  = std::max(std::sqrt(dx*dx+dy*dy), 1e-6);

            // FIX 4: 2-D dipole Bx = -mu * 3*dx*dy / r^5
            double Bx_dip    = -dipole_moment * 3.0*dx*dy / std::pow(r, 5);
            double Bx_sw     = (gy > CURRENT_SHEET_Y) ? B0 : -B0;
            double Bx_sheet  = B0 * std::tanh((gy - CURRENT_SHEET_Y)
                                               / CURRENT_SHEET_THICKNESS);
            Bx_staggered[i][j] = Bx_dip - Bx_sw + Bx_sheet;
        }

    for (int i = 0; i < static_cast<int>(By_staggered.size()); ++i)
        for (int j = 0; j < static_cast<int>(By_staggered[0].size()); ++j) {
            double gx = (sx + (i - GHOST_CELLS)) * DX;
            double gy = (sy + (j - GHOST_CELLS + 0.5)) * DY;
            if (gx < 0 || gx > NX*DX || gy < 0 || gy > NY*DY) continue;

            double dx = gx - dipole_cx, dy = gy - dipole_cy;
            double r  = std::max(std::sqrt(dx*dx+dy*dy), 1e-6);
            double By_dip = dipole_moment * (2.0*dy*dy - dx*dx) / std::pow(r, 5);
            By_staggered[i][j] = By_dip;
        }

    for (auto& row : Bz_centered) std::fill(row.begin(), row.end(), 0.0);

    std::cout << "Rank " << rank << ": staggered fields initialised.\n";
}

void initializeElectricFields(
    std::vector<std::vector<double>>& Ex_staggered,
    std::vector<std::vector<double>>& Ey_staggered,
    int local_NX, int local_NY)
{
    for (auto& row : Ex_staggered) std::fill(row.begin(), row.end(), Egsm_x_1);
    for (auto& row : Ey_staggered) std::fill(row.begin(), row.end(), Egsm_y_1);
    std::cout << "Rank " << rank << ": E-fields initialised.\n";
}

void initializeFluids() {
    try {
        if (ion_density_centered.size() != static_cast<size_t>(local_NX) ||
            (!ion_density_centered.empty() &&
             ion_density_centered[0].size() !=
                 static_cast<size_t>(local_NY + 2*GHOST_CELLS)))
            throw std::runtime_error("ion_density_centered size mismatch");

        for (int i = 0; i < local_NX; ++i)
            for (int j = 0; j < local_NY + 2*GHOST_CELLS; ++j) {
                ion_density_centered [i][j] = inflow_electron_density;
                ion_pressure_centered[i][j] = inflow_electron_density * k_B
                                              * inflow_temperature;
            }
        std::cout << "Rank " << rank << ": fluids initialised.\n";
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << ": " << e.what() << "\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

void initializeParticles() {
    int sx     = (rank % px) * (NX / px);
    int sy_idx = (rank / px) * (NY / py);
    double start_y = sy_idx * (NY / py) * DY;

    int local_p = static_cast<int>(density_1 * local_NX * local_NY * DX * DY);
    particle_positions .reserve(local_p);
    particle_velocities.reserve(local_p);

    for (int p = 0; p < local_p; ++p) {
        double x  = (sx + GHOST_CELLS)*DX + std::rand()/double(RAND_MAX)
                    * (local_NX - 2*GHOST_CELLS)*DX;
        double y  = start_y + GHOST_CELLS*DY + std::rand()/double(RAND_MAX)
                    * (local_NY - 2*GHOST_CELLS)*DY;
        double vx = std::sqrt(264.31) * (std::rand()/double(RAND_MAX) - 0.5);
        double vy = std::sqrt(264.31) * (std::rand()/double(RAND_MAX) - 0.5);
        particle_positions .push_back({x, y});
        particle_velocities.push_back({vx, vy});
    }
}

void initializeElectronFields() {
    try {
        for (int i = 0; i < local_NX; ++i)
            for (int j = 0; j < local_NY + 2*GHOST_CELLS; ++j) {
                electron_velocity_x_centered[i][j] = 0.0;
                electron_velocity_y_centered[i][j] = 0.0;
                electron_pressure_centered  [i][j] = 1e-5;
            }
        std::cout << "Rank " << rank << ": electron fields initialised.\n";
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << ": " << e.what() << "\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

void initializeSimulation(
    int local_NX, int local_NY, int rank, int size,
    double CURRENT_SHEET_Y, double CURRENT_SHEET_THICKNESS,
    double B0, double dcx, double dcy, double dm)
{
    initializeDomain();
    initializeCTGridStructure(local_NX, local_NY);
    initializeStaggeredFields(Bx_staggered, By_staggered, Bz_centered,
                              local_NX, local_NY, rank,
                              CURRENT_SHEET_Y, CURRENT_SHEET_THICKNESS,
                              B0, dcx, dcy, dm);
    initializeElectricFields(Ex_staggered, Ey_staggered, local_NX, local_NY);
    initializeFluids();
    initializeElectronFields();
    initializeParticles();
    applyStaggeredBoundaryConditionsMPI(
        Bx_staggered, By_staggered, Bz_centered,
        Ex_staggered, Ey_staggered,
        ion_density_centered, ion_velocity_x_centered, ion_velocity_y_centered,
        local_NX, local_NY, rank, size);
    std::cout << "Rank " << rank << ": simulation initialised.\n";
}

void computeStaggeredCurl(
    const std::vector<std::vector<double>>& Ex_staggered,
    const std::vector<std::vector<double>>& Ey_staggered,
    std::vector<std::vector<double>>& Bz_centered,
    const std::vector<std::vector<double>>& ion_density_centered,
    const std::vector<std::vector<double>>& Jx_staggered,
    const std::vector<std::vector<double>>& Jy_staggered,
    const std::vector<std::vector<double>>& Bx_staggered,
    const std::vector<std::vector<double>>& By_staggered,
    int local_NX, int local_NY, int rank, int size)
{
    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i) {
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j) {
            if (i >= static_cast<int>(Bz_centered.size()) ||
                j >= static_cast<int>(Bz_centered[0].size())) continue;

            // Faraday: dBz/dt = -(dEy/dx - dEx/dy)
            double dEy_dx = 0.0, dEx_dy = 0.0;
            if (i > 0 && i < local_NX && j < static_cast<int>(Ey_staggered[0].size()))
                dEy_dx = (Ey_staggered[i][j] - Ey_staggered[i-1][j]) / DX;
            if (j > 0 && j < local_NY + 2*GHOST_CELLS && i < static_cast<int>(Ex_staggered.size()))
                dEx_dy = (Ex_staggered[i][j] - Ex_staggered[i][j-1]) / DY;

            // Hall term: divergence of (J×B)/(ne) at cell centre
            double density = std::max(ion_density_centered[i][j], 1e-10);

            // Interpolate J and B to cell centre
            double Jx_c = 0.0, Jy_c = 0.0, Bx_c = 0.0, By_c = 0.0;
            if (i > 0 && i < static_cast<int>(Jx_staggered.size()))
                Jx_c = 0.5*(Jx_staggered[i][j] + Jx_staggered[i-1][j]);
            if (j > 0 && j < static_cast<int>(Jy_staggered[0].size()) &&
                i < static_cast<int>(Jy_staggered.size()))
                Jy_c = 0.5*(Jy_staggered[i][j] + Jy_staggered[i][j-1]);
            if (i > 0 && i < static_cast<int>(Bx_staggered.size()))
                Bx_c = 0.5*(Bx_staggered[i][j] + Bx_staggered[i-1][j]);
            if (j > 0 && j < static_cast<int>(By_staggered[0].size()))
                By_c = 0.5*(By_staggered[i][j] + By_staggered[i][j-1]);
            double Bz_c = Bz_centered[i][j];

            // J×B components at (i,j)
            double JxB_x_ij = Jy_c * Bz_c - Jx_c * By_c;
            double JxB_y_ij = Jx_c * Bz_c - Jy_c * Bx_c; // note: was Jx*Bz-Jy*Bx

            // FIX 3: compute J×B at neighbouring points (i±1, j±1)
            // so the divergence is non-trivial.
            auto JxB_x_at = [&](int ii, int jj) -> double {
                double Jx_n = 0.0, Jy_n = 0.0, By_n = 0.0;
                if (ii > 0 && ii < static_cast<int>(Jx_staggered.size()) && jj < static_cast<int>(Jx_staggered[0].size()))
                    Jx_n = 0.5*(Jx_staggered[ii][jj] + Jx_staggered[std::max(ii-1,0)][jj]);
                if (ii < static_cast<int>(Jy_staggered.size()) && jj < static_cast<int>(Jy_staggered[0].size()))
                    Jy_n = 0.5*(Jy_staggered[ii][jj] + Jy_staggered[ii][std::max(jj-1,0)]);
                double Bz_n = (ii < static_cast<int>(Bz_centered.size()) && jj < static_cast<int>(Bz_centered[0].size()))
                              ? Bz_centered[ii][jj] : 0.0;
                if (ii < static_cast<int>(By_staggered.size()) && jj < static_cast<int>(By_staggered[0].size()))
                    By_n = 0.5*(By_staggered[ii][jj] + By_staggered[ii][std::max(jj-1,0)]);
                return Jy_n * Bz_n - Jx_n * By_n;
            };
            auto JxB_y_at = [&](int ii, int jj) -> double {
                double Jx_n = 0.0, Jy_n = 0.0, Bx_n = 0.0;
                if (ii > 0 && ii < static_cast<int>(Jx_staggered.size()) && jj < static_cast<int>(Jx_staggered[0].size()))
                    Jx_n = 0.5*(Jx_staggered[ii][jj] + Jx_staggered[std::max(ii-1,0)][jj]);
                if (ii < static_cast<int>(Jy_staggered.size()) && jj < static_cast<int>(Jy_staggered[0].size()))
                    Jy_n = 0.5*(Jy_staggered[ii][jj] + Jy_staggered[ii][std::max(jj-1,0)]);
                double Bz_n = (ii < static_cast<int>(Bz_centered.size()) && jj < static_cast<int>(Bz_centered[0].size()))
                              ? Bz_centered[ii][jj] : 0.0;
                if (ii > 0 && ii < static_cast<int>(Bx_staggered.size()) && jj < static_cast<int>(Bx_staggered[0].size()))
                    Bx_n = 0.5*(Bx_staggered[ii][jj] + Bx_staggered[std::max(ii-1,0)][jj]);
                return Jx_n * Bz_n - Jy_n * Bx_n;
            };

            // FIX 3: divergence ∇·(J×B) = d(JxBx)/dx + d(JxBy)/dy
            double dJxBx_dx = 0.0, dJxBy_dy = 0.0;
            if (i+1 < local_NX && i > 0)
                dJxBx_dx = (JxB_x_at(i+1, j) - JxB_x_at(i-1, j)) / (2.0*DX);
            if (j+1 < local_NY + 2*GHOST_CELLS && j > 0)
                dJxBy_dy = (JxB_y_at(i, j+1) - JxB_y_at(i, j-1)) / (2.0*DY);

            double hall_term = (dJxBx_dx + dJxBy_dy) / (QE * density);

            Bz_centered[i][j] -= DT * (dEy_dx - dEx_dy + hall_term);
        }
    }

    exchangeGhostCellsMPI(Bz_centered, "Bz_centered", local_NX, local_NY, rank, size);
}

void updateElectricFieldCT(
    std::vector<std::vector<double>>& Ex_staggered,
    std::vector<std::vector<double>>& Ey_staggered,
    const std::vector<std::vector<double>>& Bx_staggered,
    const std::vector<std::vector<double>>& By_staggered,
    const std::vector<std::vector<double>>& Bz_centered,
    const std::vector<std::vector<double>>& vx,
    const std::vector<std::vector<double>>& vy,
    const std::vector<std::vector<double>>& electron_pressure_centered,
    const std::vector<std::vector<double>>& ion_density_centered,
    const std::vector<std::vector<double>>& Jx_staggered,
    const std::vector<std::vector<double>>& Jy_staggered,
    int local_NX, int local_NY)
{
    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS + 1; ++i) {
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j) {
            if (i >= static_cast<int>(Ex_staggered.size()) ||
                j >= static_cast<int>(Ex_staggered[0].size())) continue;

            double grad_Pe_x = 0.0;
            if (i < GHOST_CELLS + 3)
                grad_Pe_x = (-25*electron_pressure_centered[i][j]
                             +48*electron_pressure_centered[i+1][j]
                             -36*electron_pressure_centered[i+2][j]
                             +16*electron_pressure_centered[i+3][j]
                              -3*electron_pressure_centered[i+4][j]) / (12.0*DX);
            else if (i > local_NX + GHOST_CELLS - 4)
                grad_Pe_x = ( 25*electron_pressure_centered[i][j]
                             -48*electron_pressure_centered[i-1][j]
                             +36*electron_pressure_centered[i-2][j]
                             -16*electron_pressure_centered[i-3][j]
                              +3*electron_pressure_centered[i-4][j]) / (12.0*DX);
            else
                grad_Pe_x = (-electron_pressure_centered[i+2][j]
                             +8*electron_pressure_centered[i+1][j]
                             -8*electron_pressure_centered[i-1][j]
                             +   electron_pressure_centered[i-2][j]) / (12.0*DX);

            double hall_x = 0.0;
            if (j > 0 && j < local_NY + 2*GHOST_CELLS) {
                double Jy_i = (i < local_NX-1 && j < static_cast<int>(Jy_staggered[0].size())-1)
                              ? 0.5*(Jy_staggered[i][j] + Jy_staggered[i+1][j]) : 0.0;
                double By_i = (i < local_NX-1 && j < static_cast<int>(By_staggered[0].size())-1)
                              ? 0.5*(By_staggered[i][j] + By_staggered[i+1][j]) : By_staggered[i][j];
                double Bz_v = (i < local_NX-1) ? 0.5*(Bz_centered[i][j]+Bz_centered[i+1][j]) : 0.0;
                double n    = std::max(ion_density_centered[i][j], 1e-10);
                hall_x = (Jy_i*Bz_v - Jx_staggered[i][j]*By_i) / (n*QE);
            }

            double vy_i = (i < local_NX-1) ? 0.5*(vy[i][j]+vy[i+1][j]) : vy[i][j];
            double vcB_x = vy_i*Bz_centered[i][j]
                          - vx[i][j]*0.5*(By_staggered[i][j]+By_staggered[i+1][j]);

            Ex_staggered[i][j] = -vcB_x - grad_Pe_x + hall_x;
        }
    }

    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i) {
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS + 1; ++j) {
            if (i >= static_cast<int>(Ey_staggered.size()) ||
                j >= static_cast<int>(Ey_staggered[0].size())) continue;

            double grad_Pe_y = 0.0;
            if (j < GHOST_CELLS + 3)
                grad_Pe_y = (-25*electron_pressure_centered[i][j]
                             +48*electron_pressure_centered[i][j+1]
                             -36*electron_pressure_centered[i][j+2]
                             +16*electron_pressure_centered[i][j+3]
                              -3*electron_pressure_centered[i][j+4]) / (12.0*DY);
            else if (j > local_NY + GHOST_CELLS - 4)
                grad_Pe_y = ( 25*electron_pressure_centered[i][j]
                             -48*electron_pressure_centered[i][j-1]
                             +36*electron_pressure_centered[i][j-2]
                             -16*electron_pressure_centered[i][j-3]
                              +3*electron_pressure_centered[i][j-4]) / (12.0*DY);
            else
                grad_Pe_y = (-electron_pressure_centered[i][j+2]
                             +8*electron_pressure_centered[i][j+1]
                             -8*electron_pressure_centered[i][j-1]
                             +   electron_pressure_centered[i][j-2]) / (12.0*DY);

            double hall_y = 0.0;
            if (i > 0 && i < local_NX) {
                double Jx_j = (j < local_NY-1 && i < static_cast<int>(Jx_staggered.size())-1)
                              ? 0.5*(Jx_staggered[i][j]+Jx_staggered[i][j+1]) : 0.0;
                double Bx_j = (j < local_NY-1 && i < static_cast<int>(Bx_staggered.size())-1)
                              ? 0.5*(Bx_staggered[i][j]+Bx_staggered[i][j+1]) : Bx_staggered[i][j];
                double Bz_v = (j < local_NY-1) ? 0.5*(Bz_centered[i][j]+Bz_centered[i][j+1]) : 0.0;
                double n    = std::max(ion_density_centered[i][j], 1e-10);
                hall_y = (Jx_j*Bz_v - Jy_staggered[i][j]*Bx_j) / (n*QE);
            }

            double vx_j = (j < local_NY-1) ? 0.5*(vx[i][j]+vx[i][j+1]) : vx[i][j];
            double vcB_y = vx_j*Bz_centered[i][j]
                          - vy[i][j]*0.5*(Bx_staggered[i][j]+Bx_staggered[i][j+1]);

            Ey_staggered[i][j] = -vcB_y - grad_Pe_y + hall_y;
        }
    }
}

double calculateInflowVelocityMPI(
    const std::vector<std::vector<double>>& ion_velocity_x_centered,
    const std::vector<std::vector<double>>& ion_velocity_y_centered,
    int global_x_point_i, int global_x_point_j,
    int local_NX, int local_NY, int rank, int size)
{
    double inflow_velocity = 0.0;
    int li = global_x_point_i - (rank % px) * (NX / px);
    int lj = global_x_point_j - (rank / px) * (NY / py);

    if (li >= GHOST_CELLS && li < local_NX - GHOST_CELLS &&
        lj >= GHOST_CELLS && lj < local_NY + GHOST_CELLS) {
        double vx_ = ion_velocity_x_centered[li][lj];
        double vy_ = ion_velocity_y_centered[li][lj];
        inflow_velocity = std::sqrt(vx_*vx_ + vy_*vy_);
    }

    MPI_Bcast(&inflow_velocity, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    return inflow_velocity;
}

void computeDerivativesMPI(
    const std::vector<std::vector<double>>& phi_centered,
    std::vector<std::vector<double>>& dPhi_dx_staggered,
    std::vector<std::vector<double>>& dPhi_dy_staggered,
    int local_NX, int local_NY, int rank, int size)
{
    exchangeGhostCellsMPI(
        const_cast<std::vector<std::vector<double>>&>(phi_centered),
        "phi_centered", local_NX, local_NY, rank, size);

    for (int i = GHOST_CELLS; i < local_NX + 1 - GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j)
            if (i < static_cast<int>(dPhi_dx_staggered.size()) &&
                j < static_cast<int>(dPhi_dx_staggered[0].size()))
                dPhi_dx_staggered[i][j] = (phi_centered[i][j] - phi_centered[i-1][j]) / DX;

    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < local_NY + 1; ++j)
            if (i < static_cast<int>(dPhi_dy_staggered.size()) &&
                j < static_cast<int>(dPhi_dy_staggered[0].size()))
                dPhi_dy_staggered[i][j] = (phi_centered[i][j] - phi_centered[i][j-1]) / DY;

    exchangeGhostCellsMPI(dPhi_dx_staggered, "dPhi_dx", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(dPhi_dy_staggered, "dPhi_dy", local_NX, local_NY, rank, size);
}

void applyBorisCorrectionMPI(
    std::vector<std::vector<double>>& Bx_staggered,
    std::vector<std::vector<double>>& By_staggered,
    const std::vector<std::vector<double>>& phi_B_centered,
    int local_NX, int local_NY, int rank, int size)
{
    std::vector<std::vector<double>> dPhi_dx(local_NX+1, std::vector<double>(local_NY+2*GHOST_CELLS, 0.0));
    std::vector<std::vector<double>> dPhi_dy(local_NX,   std::vector<double>(local_NY+2*GHOST_CELLS+1, 0.0));
    computeDerivativesMPI(phi_B_centered, dPhi_dx, dPhi_dy, local_NX, local_NY, rank, size);

    for (size_t i = 0; i < Bx_staggered.size(); ++i)
        for (size_t j = 0; j < Bx_staggered[0].size(); ++j)
            Bx_staggered[i][j] -= dPhi_dx[i][j];

    for (size_t i = 0; i < By_staggered.size(); ++i)
        for (size_t j = 0; j < By_staggered[0].size(); ++j)
            By_staggered[i][j] -= dPhi_dy[i][j];

    exchangeGhostCellsMPI(Bx_staggered, "Bx", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(By_staggered, "By", local_NX, local_NY, rank, size);
}

double computeMagneticDivergenceMPI(
    std::vector<std::vector<double>>& Bx_staggered,
    std::vector<std::vector<double>>& By_staggered,
    const std::vector<std::vector<double>>& Bz_centered,
    std::vector<std::vector<double>>& div_B,
    int local_NX, int local_NY, int rank, int size)
{
    exchangeGhostCellsMPI(Bx_staggered, "Bx", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(By_staggered, "By", local_NX, local_NY, rank, size);

    std::vector<std::vector<double>> dBx(local_NX, std::vector<double>(local_NY+2*GHOST_CELLS, 0.0));
    std::vector<std::vector<double>> dBy(local_NX, std::vector<double>(local_NY+2*GHOST_CELLS, 0.0));

    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j) {
            if (i+1 < static_cast<int>(Bx_staggered.size()) && i > 0)
                dBx[i][j] = (Bx_staggered[i+1][j] - Bx_staggered[i][j]) / DX;
            if (j+1 < static_cast<int>(By_staggered[i].size()) && j > 0)
                dBy[i][j] = (By_staggered[i][j+1] - By_staggered[i][j]) / DY;
        }

    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j)
            div_B[i][j] = dBx[i][j] + dBy[i][j];

    exchangeGhostCellsMPI(div_B, "div_B", local_NX, local_NY, rank, size);

    double loc_max = 0.0;
    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j)
            loc_max = std::max(loc_max, std::abs(div_B[i][j]));

    double glob_max = 0.0;
    MPI_Reduce(&loc_max, &glob_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) std::cout << "Max |∇·B| = " << glob_max << "\n";
    return glob_max;
}

std::vector<std::vector<double>> computeMagneticScalarPotentialMPI(
    const std::vector<std::vector<double>>& local_div_B,
    int local_NX, int local_NY, int levels, int rank, int size)
{
    return solvePoissonMultigridMPI(local_div_B, local_NX, local_NY, levels,
                                    "phi_B", rank, size);
}

std::pair<int,int> findXPointFromPotentialMPI(
    const std::vector<std::vector<double>>& local_phi)
{
    int    loc_i = -1, loc_j = -1;
    double loc_min = std::numeric_limits<double>::max();

    for (int i = GHOST_CELLS+1; i < local_NX - GHOST_CELLS - 1; ++i)
        for (int j = GHOST_CELLS+1; j < local_NY - GHOST_CELLS - 1; ++j) {
            double d2x = local_phi[i+1][j] - 2*local_phi[i][j] + local_phi[i-1][j];
            double d2y = local_phi[i][j+1] - 2*local_phi[i][j] + local_phi[i][j-1];
            double curv = std::abs(d2x + d2y);
            if (curv < loc_min) { loc_min = curv; loc_i = i; loc_j = j; }
        }


    double glob_min;
    MPI_Allreduce(&loc_min, &glob_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);

    // Ranks that don't own the minimum set their index to -1
    if (std::abs(loc_min - glob_min) > 1e-40) { loc_i = -1; loc_j = -1; }

    // Each rank reports its i; the one with the real value wins via MAX
    int glob_i, glob_j;
    MPI_Allreduce(&loc_i, &glob_i, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_j, &glob_j, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    // Convert to global coordinates
    int gx = (rank % px) * (NX / px) + glob_i - GHOST_CELLS;
    int gy = (rank / px) * (NY / py) + glob_j - GHOST_CELLS;
    return {gx, gy};
}

void calculateTotalCurrentFromAmpere(
    std::vector<std::vector<double>>& Jx_staggered,
    std::vector<std::vector<double>>& Jy_staggered,
    std::vector<std::vector<double>>& Jz_centered,
    const std::vector<std::vector<double>>& Bz_centered,
    const std::vector<std::vector<double>>& Bx_staggered,
    const std::vector<std::vector<double>>& By_staggered,
    const std::vector<std::vector<double>>& ion_density_centered)
{
    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS + 1; ++i)
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j)
            if (i < static_cast<int>(Jx_staggered.size()) &&
                j < static_cast<int>(Jx_staggered[i].size()) && j > 0)
                Jx_staggered[i][j] =
                    (Bz_centered[std::min(i,local_NX-1)][j]
                   - Bz_centered[std::min(i,local_NX-1)][j-1]) / (DY * MU_0);

    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j)
            if (i < static_cast<int>(Jy_staggered.size()) &&
                j < static_cast<int>(Jy_staggered[i].size()) && i > 0)
                Jy_staggered[i][j] =
                    -(Bz_centered[i][std::min(j,local_NY-1)]
                    - Bz_centered[i-1][std::min(j,local_NY-1)]) / (DX * MU_0);

    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j) {
            double dBy = (i < static_cast<int>(By_staggered.size())-1)
                         ? (By_staggered[i][j]-By_staggered[i-1][j])/DX : 0.0;
            double dBx = (j < static_cast<int>(Bx_staggered[0].size())-1)
                         ? (Bx_staggered[i][j]-Bx_staggered[i][j-1])/DY : 0.0;
            Jz_centered[i][j] = (dBy - dBx) / MU_0;
        }
}

std::vector<WENOWeights> precomputeWENOWeightsMPI(int num_weights) {
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (num_weights < size) {
        if (rank == 0) std::cerr << "Error: num_weights < nprocs\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int per = num_weights / size;
    int rem = num_weights % size;
    int cnt = per + (rank < rem ? 1 : 0);

    std::vector<WENOWeights> w(cnt);
    for (auto& wi : w) {
        wi.alpha0 = 0.1;  // d0
        wi.alpha1 = 0.6;  // d1
        wi.alpha2 = 0.3;  // d2
    }
    return w;
}

void applyWENO(
    std::vector<std::vector<double>>& field,
    const std::vector<WENOWeights>& /*weights*/,  
    const std::string& field_type)
{
    const double eps = 1e-36;
    const double d0=0.1, d1=0.6, d2=0.3;

    exchangeGhostCellsMPI(field, field_type, local_NX, local_NY, rank, size);

    std::vector<std::vector<double>> tmp = field;

    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i) {
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j) {
            // boundary fallback — low-order one-sided
            if (i < GHOST_CELLS+2) {
                tmp[i][j] = (-3*field[i][j]+4*field[i+1][j]-field[i+2][j])/(2*DX);
                continue;
            }
            if (i >= local_NX - GHOST_CELLS - 2) {
                tmp[i][j] = (3*field[i][j]-4*field[i-1][j]+field[i-2][j])/(2*DX);
                continue;
            }
            if (j < GHOST_CELLS+2) {
                tmp[i][j] = (-3*field[i][j]+4*field[i][j+1]-field[i][j+2])/(2*DY);
                continue;
            }
            if (j >= local_NY + GHOST_CELLS - 2) {
                tmp[i][j] = (3*field[i][j]-4*field[i][j-1]+field[i][j-2])/(2*DY);
                continue;
            }

            // 5-point WENO stencil in x
            double f0=field[i-2][j], f1=field[i-1][j], f2=field[i][j],
                   f3=field[i+1][j], f4=field[i+2][j];


            double b0 = 13.0/12.0*std::pow(f0-2*f1+f2,2) + 0.25*std::pow(f0-4*f1+3*f2,2);
            double b1 = 13.0/12.0*std::pow(f1-2*f2+f3,2) + 0.25*std::pow(f1-f3,2);
            double b2 = 13.0/12.0*std::pow(f2-2*f3+f4,2) + 0.25*std::pow(3*f2-4*f3+f4,2);

            double a0 = d0/std::pow(eps+b0,2);
            double a1 = d1/std::pow(eps+b1,2);
            double a2 = d2/std::pow(eps+b2,2);
            double sum = a0+a1+a2;
            double w0=a0/sum, w1=a1/sum, w2=a2/sum;

            double P0 = ( 2*f0 - 7*f1 + 11*f2) / 6.0;
            double P1 = (-  f1 + 5*f2 +  2*f3) / 6.0;
            double P2 = ( 2*f2 + 5*f3 -    f4) / 6.0;

            tmp[i][j] = w0*P0 + w1*P1 + w2*P2;
        }
    }

    field = tmp;
    exchangeGhostCellsMPI(field, field_type, local_NX, local_NY, rank, size);
}

void updateFields(
    std::vector<std::vector<double>>& Ex_staggered,
    std::vector<std::vector<double>>& Ey_staggered,
    std::vector<std::vector<double>>& Bz_centered,
    const std::vector<std::vector<double>>& Jx_staggered,
    const std::vector<std::vector<double>>& Jy_staggered,
    std::vector<std::vector<double>>& Bx_staggered,
    std::vector<std::vector<double>>& By_staggered,
    const std::vector<std::vector<double>>& vx,
    const std::vector<std::vector<double>>& vy,
    const std::vector<std::vector<double>>& electron_pressure_centered,
    int local_NX, int local_NY, int rank, int size)
{
    // Step 1: dE/dt contribution from current
    for (int i = GHOST_CELLS; i < local_NX+1; ++i)
        for (int j = GHOST_CELLS; j < local_NY+GHOST_CELLS; ++j)
            if (i < static_cast<int>(Ex_staggered.size()) &&
                j < static_cast<int>(Ex_staggered[i].size()) &&
                i < static_cast<int>(Jy_staggered.size()) &&
                j < static_cast<int>(Jy_staggered[i].size()))
                Ex_staggered[i][j] += DT/EPS_0 * Jy_staggered[i][j];

    for (int i = GHOST_CELLS; i < local_NX; ++i)
        for (int j = GHOST_CELLS; j < local_NY+GHOST_CELLS+1; ++j)
            if (i < static_cast<int>(Ey_staggered.size()) &&
                j < static_cast<int>(Ey_staggered[i].size()) &&
                i < static_cast<int>(Jx_staggered.size()) &&
                j < static_cast<int>(Jx_staggered[i].size()))
                Ey_staggered[i][j] -= DT/EPS_0 * Jx_staggered[i][j];

    // FIX 13: exchange each field individually (not via batch that copies)
    exchangeGhostCellsMPI(Ex_staggered, "Ex", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(Ey_staggered, "Ey", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(Bz_centered,  "Bz", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(Bx_staggered, "Bx", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(By_staggered, "By", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(
        const_cast<std::vector<std::vector<double>>&>(electron_pressure_centered),
        "Pe", local_NX, local_NY, rank, size);

    updateElectricFieldCT(Ex_staggered, Ey_staggered,
                          Bx_staggered, By_staggered, Bz_centered,
                          vx, vy, electron_pressure_centered,
                          ion_density_centered,
                          Jx_staggered, Jy_staggered,
                          local_NX, local_NY);

    computeStaggeredCurl(Ex_staggered, Ey_staggered, Bz_centered,
                         ion_density_centered,
                         Jx_staggered, Jy_staggered,
                         Bx_staggered, By_staggered,
                         local_NX, local_NY, rank, size);

    applyStaggeredBoundaryConditionsMPI(
        Bx_staggered, By_staggered, Bz_centered,
        Ex_staggered, Ey_staggered,
        ion_density_centered, ion_velocity_x_centered, ion_velocity_y_centered,
        local_NX, local_NY, rank, size);

    if (rank == 0) std::cout << "Fields updated (CT).\n";
}

void updateElectronVelocity(
    std::vector<std::vector<double>>& electron_velocity_x,
    std::vector<std::vector<double>>& electron_velocity_y,
    std::vector<std::vector<double>>& Ex_staggered,
    std::vector<std::vector<double>>& Ey_staggered,
    std::vector<std::vector<double>>& Bz_centered,
    std::vector<std::vector<double>>& electron_pressure_centered,
    std::vector<std::vector<double>>& ion_density_centered,
    int local_NX, int local_NY, int rank, int size)
{
    exchangeGhostCellsMPI(Ex_staggered,             "Ex", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(Ey_staggered,             "Ey", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(Bz_centered,              "Bz", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(electron_pressure_centered,"Pe", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(ion_density_centered,      "n",  local_NX, local_NY, rank, size);

    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j) {
            double n = std::max(ion_density_centered[i][j], 1e-10);

            double gpx = (electron_pressure_centered[i+1][j] -
                          electron_pressure_centered[i-1][j]) / (2.0*DX);
            double gpy = (electron_pressure_centered[i][j+1] -
                          electron_pressure_centered[i][j-1]) / (2.0*DY);

            double Ex_v = (i < static_cast<int>(Ex_staggered.size())-1)
                          ? 0.5*(Ex_staggered[i][j]+Ex_staggered[i+1][j])
                          : Ex_staggered[i][j];
            double Ey_v = (j < static_cast<int>(Ey_staggered[0].size())-1)
                          ? 0.5*(Ey_staggered[i][j]+Ey_staggered[i][j+1])
                          : Ey_staggered[i][j];
            double Bz_v = Bz_centered[i][j];

            electron_velocity_x[i][j] = -Ex_v/QE - gpx/(QE*n)
                                        + electron_velocity_y[i][j]*Bz_v/MU_0;
            electron_velocity_y[i][j] = -Ey_v/QE - gpy/(QE*n)
                                        - electron_velocity_x[i][j]*Bz_v/MU_0;
        }
}

void gatherParticleDataMPI(
    const std::vector<std::vector<double>>& local_data,
    std::vector<std::vector<double>>& global_data)
{
    
    int cols = local_data.empty() ? 2 : static_cast<int>(local_data[0].size());
    std::vector<double> local_flat;
    local_flat.reserve(local_data.size() * cols);
    for (const auto& p : local_data)
        local_flat.insert(local_flat.end(), p.begin(), p.end());

    int local_cnt = static_cast<int>(local_flat.size());
    std::vector<int> counts(size, 0);
    MPI_Gather(&local_cnt, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<int> displs(size, 0);
    std::vector<double> global_flat;
    if (rank == 0) {
        for (int r = 1; r < size; ++r)
            displs[r] = displs[r-1] + counts[r-1];
        int total = displs[size-1] + counts[size-1];
        global_flat.resize(total);
    }

    MPI_Gatherv(local_flat.data(), local_cnt, MPI_DOUBLE,
                global_flat.data(), counts.data(), displs.data(),
                MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        global_data.clear();
        for (size_t k = 0; k + cols <= global_flat.size(); k += cols) {
            std::vector<double> entry(global_flat.begin()+k,
                                     global_flat.begin()+k+cols);
            global_data.push_back(std::move(entry));
        }
    }
}

void injectParticles(int rank, int size, int px, int py,
                     int local_NY, double DX, double DY, int GHOST_CELLS,
                     double DT, double injection_area, int step,
                     std::vector<std::vector<double>>& particle_positions,
                     std::vector<std::vector<double>>& particle_velocities)
{
    int y_rank = rank / px;
    double start_y = y_rank * local_NY * DY;
    double end_y   = start_y + (local_NY - 2*GHOST_CELLS) * DY;

    double inj_density = MIN_SOLAR_WIND_DENSITY
        + (std::rand()/double(RAND_MAX)) * (MAX_SOLAR_WIND_DENSITY - MIN_SOLAR_WIND_DENSITY);
    double inj_speed   = MIN_SOLAR_WIND_SPEED
        + (std::rand()/double(RAND_MAX)) * (MAX_SOLAR_WIND_SPEED   - MIN_SOLAR_WIND_SPEED);

    int n_inj = static_cast<int>(inj_density * injection_area * DT / size);

    for (int k = 0; k < n_inj; ++k) {
        double y  = start_y + (std::rand()/double(RAND_MAX)) * (end_y - start_y);
        double vx = inj_speed * (1.0 + 0.05*(std::rand()/double(RAND_MAX)-0.5));
        double vy = inj_speed * 0.1  * (std::rand()/double(RAND_MAX)-0.5);
        particle_positions .push_back({0.0, y});
        particle_velocities.push_back({vx, vy});
    }

    if (rank == 0 && step % MONITOR_INTERVAL == 0) {
        std::vector<std::vector<double>> gp, gv;
        gatherParticleDataMPI(particle_positions,  gp);
        gatherParticleDataMPI(particle_velocities, gv);
        if (!gp.empty())
            std::cout << "Step " << step << ": particles = " << gp.size() << "\n";
    }
}

void borisPushParticlesMPI()
{
    // FIX 9: declare start_x/start_y before use
    int start_x_idx = (rank % px) * (NX / px);
    int start_y_idx = (rank / px) * (NY / py);

    std::vector<std::vector<double>> new_pos, new_vel;
    std::vector<double> out_buf;   // particles leaving to the right

    for (size_t p = 0; p < particle_positions.size(); ++p) {
        double x  = particle_positions [p][0];
        double y  = particle_positions [p][1];
        double vx = particle_velocities[p][0];
        double vy = particle_velocities[p][1];

        x += vx * DT;
        y += vy * DT;

        // Reflect at y-walls
        if (y < 0.0)       { y  = -y;              vy = std::abs(vy); }
        if (y >= NY * DY)  { y  = 2.0*NY*DY - y;   vy = -std::abs(vy); }

        // Remove particles leaving through global x-boundaries
        if (x < 0.0 || x >= NX*DX) continue;

        double x_hi = (start_x_idx + NX/px) * DX;
        if (x >= x_hi) {
            // Particle leaving this subdomain to the right
            out_buf.insert(out_buf.end(), {x, y, vx, vy});
            continue;
        }

        // FIX 9: keep particles that are still in [x_lo, x_hi)
        new_pos.push_back({x, y});
        new_vel.push_back({vx, vy});
    }

    // Exchange with neighbours (Sendrecv to avoid request-count issues)
    int prev_r = (rank % px == 0)      ? MPI_PROC_NULL : rank - 1;
    int next_r = (rank % px == px - 1) ? MPI_PROC_NULL : rank + 1;

    int send_n = static_cast<int>(out_buf.size());
    int recv_n = 0;
    MPI_Sendrecv(&send_n, 1, MPI_INT, next_r, 60,
                 &recv_n, 1, MPI_INT, prev_r, 60,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    std::vector<double> in_buf(recv_n);
    MPI_Sendrecv(out_buf.data(), send_n, MPI_DOUBLE, next_r, 61,
                 in_buf.data(),  recv_n, MPI_DOUBLE, prev_r, 61,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    for (int k = 0; k+3 < recv_n; k += 4) {
        new_pos.push_back({in_buf[k],   in_buf[k+1]});
        new_vel.push_back({in_buf[k+2], in_buf[k+3]});
    }

    particle_positions  = std::move(new_pos);
    particle_velocities = std::move(new_vel);

    std::cout << "Rank " << rank << ": particles = "
              << particle_positions.size() << "\n";
}

void smoothDivergenceField(
    const std::vector<std::vector<double>>& div,
    std::vector<std::vector<double>>& sdiv)
{
    int rows = static_cast<int>(div.size());
    int cols = static_cast<int>(div[0].size());
    sdiv.assign(rows, std::vector<double>(cols, 0.0));

    for (int i = GHOST_CELLS; i < rows - GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < cols - GHOST_CELLS; ++j)
            sdiv[i][j] = 0.25*(div[i+1][j]+div[i-1][j]+div[i][j+1]+div[i][j-1]);

    exchangeGhostCellsMPI(sdiv, "sdiv", local_NX, local_NY, rank, size);
}

void updateIonDensity() {
    if (ion_density_centered.size() != static_cast<size_t>(local_NX)) {
        std::cerr << "Rank " << rank << ": ion_density_centered size mismatch\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    auto new_d = ion_density_centered;
    exchangeGhostCellsMPI(ion_density_centered, "n", local_NX, local_NY, rank, size);

    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j) {
            double fx = (ion_density_centered[i  ][j]*ion_velocity_x_centered[i  ][j]
                        -ion_density_centered[i-1][j]*ion_velocity_x_centered[i-1][j]) / DX;
            double fy = (ion_density_centered[i][j  ]*ion_velocity_y_centered[i][j  ]
                        -ion_density_centered[i][j-1]*ion_velocity_y_centered[i][j-1]) / DY;
            new_d[i][j] = std::max(ion_density_centered[i][j] - DT*(fx+fy), 1e-10);
        }

    ion_density_centered = new_d;
    exchangeGhostCellsMPI(ion_density_centered, "n", local_NX, local_NY, rank, size);
}

void updateIonVelocity() {
    auto new_vx = ion_velocity_x_centered;
    auto new_vy = ion_velocity_y_centered;

    exchangeGhostCellsMPI(ion_pressure_centered,   "p",  local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(ion_velocity_x_centered, "vx", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(ion_velocity_y_centered, "vy", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(Ex_staggered,            "Ex", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(Ey_staggered,            "Ey", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(Bz_centered,             "Bz", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(Bx_staggered,            "Bx", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(By_staggered,            "By", local_NX, local_NY, rank, size);

    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j) {
            double n  = std::max(ion_density_centered[i][j], 1e-10);
            double dpx = (ion_pressure_centered[i+1][j]-ion_pressure_centered[i-1][j])/(2*DX);
            double dpy = (ion_pressure_centered[i][j+1]-ion_pressure_centered[i][j-1])/(2*DY);

            double Ex_c = (i < static_cast<int>(Ex_staggered.size())-1)
                          ? 0.5*(Ex_staggered[i][j]+Ex_staggered[i+1][j]) : Ex_staggered[i][j];
            double Ey_c = (j < static_cast<int>(Ey_staggered[0].size())-1)
                          ? 0.5*(Ey_staggered[i][j]+Ey_staggered[i][j+1]) : Ey_staggered[i][j];
            double Bz_v  = Bz_centered[i][j];

            double Fx = QI/MI * (Ex_c + ion_velocity_y_centered[i][j]*Bz_v);
            double Fy = QI/MI * (Ey_c - ion_velocity_x_centered[i][j]*Bz_v);

            double adv_x = ion_velocity_x_centered[i][j]*(ion_velocity_x_centered[i+1][j]-ion_velocity_x_centered[i-1][j])/(2*DX);
            double adv_y = ion_velocity_y_centered[i][j]*(ion_velocity_y_centered[i][j+1]-ion_velocity_y_centered[i][j-1])/(2*DY);

            new_vx[i][j] -= DT*(adv_x + dpx/n - Fx);
            new_vy[i][j] -= DT*(adv_y + dpy/n - Fy);
        }

    ion_velocity_x_centered = new_vx;
    ion_velocity_y_centered = new_vy;
    exchangeGhostCellsMPI(ion_velocity_x_centered, "vx", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(ion_velocity_y_centered, "vy", local_NX, local_NY, rank, size);
}

void updateIonPressureMPI() {
    auto new_p = ion_pressure_centered;

    exchangeGhostCellsMPI(ion_pressure_centered,   "p",  local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(ion_velocity_x_centered, "vx", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(ion_velocity_y_centered, "vy", local_NX, local_NY, rank, size);

    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j) {
            double p  = std::max(ion_pressure_centered[i][j], 1e-10);
            double fx = (ion_velocity_x_centered[i][j]*p
                        -ion_velocity_x_centered[i-1][j]*ion_pressure_centered[i-1][j])/DX;
            double fy = (ion_velocity_y_centered[i][j]*p
                        -ion_velocity_y_centered[i][j-1]*ion_pressure_centered[i][j-1])/DY;
            double divv = (ion_velocity_x_centered[i+1][j]-ion_velocity_x_centered[i-1][j])/(2*DX)
                         +(ion_velocity_y_centered[i][j+1]-ion_velocity_y_centered[i][j-1])/(2*DY);
            new_p[i][j] = std::max(p - DT*(fx+fy+GAMMA*p*smoothDivergence(divv)), 1e-10);
        }

    ion_pressure_centered = new_p;
    exchangeGhostCellsMPI(ion_pressure_centered, "p", local_NX, local_NY, rank, size);

    double loc_max=0, loc_min=std::numeric_limits<double>::max();
    for (int i=GHOST_CELLS;i<local_NX-GHOST_CELLS;++i)
        for (int j=GHOST_CELLS;j<local_NY+GHOST_CELLS;++j) {
            loc_max = std::max(loc_max, ion_pressure_centered[i][j]);
            loc_min = std::min(loc_min, ion_pressure_centered[i][j]);
        }

    double gmax, gmin;
    MPI_Allreduce(&loc_max, &gmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_min, &gmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    if (rank==0) std::cout << "Pressure: max=" << gmax << " min=" << gmin << "\n";
}

void updateIonFluid() {
    auto new_n  = ion_density_centered;
    auto new_vx = ion_velocity_x_centered;
    auto new_vy = ion_velocity_y_centered;
    auto new_p  = ion_pressure_centered;

    exchangeGhostCellsMPI(Bz_centered,             "Bz", local_NX, local_NY, rank, size);
    std::vector<std::vector<double>> dBz_dx(local_NX, std::vector<double>(local_NY+2*GHOST_CELLS,0));
    std::vector<std::vector<double>> dBz_dy(local_NX, std::vector<double>(local_NY+2*GHOST_CELLS,0));
    computeDerivativesMPI(Bz_centered, dBz_dx, dBz_dy, local_NX, local_NY, rank, size);

    exchangeGhostCellsMPI(Ex_staggered,            "Ex", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(Ey_staggered,            "Ey", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(ion_density_centered,    "n",  local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(ion_velocity_x_centered, "vx", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(ion_velocity_y_centered, "vy", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(ion_pressure_centered,   "p",  local_NX, local_NY, rank, size);

    for (int i = GHOST_CELLS; i < local_NX - GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < local_NY + GHOST_CELLS; ++j) {
            double n  = std::max(ion_density_centered[i][j], 1e-10);

            // Continuity
            double fx = (ion_density_centered[i][j]*ion_velocity_x_centered[i][j]
                        -ion_density_centered[i-1][j]*ion_velocity_x_centered[i-1][j])/DX;
            double fy = (ion_density_centered[i][j]*ion_velocity_y_centered[i][j]
                        -ion_density_centered[i][j-1]*ion_velocity_y_centered[i][j-1])/DY;
            new_n[i][j] -= DT*(fx+fy);

            // Momentum
            double dpx = (ion_pressure_centered[i+1][j]-ion_pressure_centered[i-1][j])/(2*DX);
            double dpy = (ion_pressure_centered[i][j+1]-ion_pressure_centered[i][j-1])/(2*DY);
            double Ex_c = (i < static_cast<int>(Ex_staggered.size())-1)
                          ? 0.5*(Ex_staggered[i][j]+Ex_staggered[i+1][j]) : Ex_staggered[i][j];
            double Ey_c = (j < static_cast<int>(Ey_staggered[0].size())-1)
                          ? 0.5*(Ey_staggered[i][j]+Ey_staggered[i][j+1]) : Ey_staggered[i][j];
            double Bz_v = Bz_centered[i][j];
            double Fx = QI/MI*(Ex_c + ion_velocity_y_centered[i][j]*Bz_v);
            double Fy = QI/MI*(Ey_c - ion_velocity_x_centered[i][j]*Bz_v);
            double ax = ion_velocity_x_centered[i][j]*(ion_velocity_x_centered[i+1][j]-ion_velocity_x_centered[i-1][j])/(2*DX);
            double ay = ion_velocity_y_centered[i][j]*(ion_velocity_y_centered[i][j+1]-ion_velocity_y_centered[i][j-1])/(2*DY);
            new_vx[i][j] -= DT*(ax + dpx/n - Fx);
            new_vy[i][j] -= DT*(ay + dpy/n - Fy);

            // Energy
            double p   = ion_pressure_centered[i][j];
            double fpx = (ion_velocity_x_centered[i][j]*p
                         -ion_velocity_x_centered[i-1][j]*ion_pressure_centered[i-1][j])/DX;
            double fpy = (ion_velocity_y_centered[i][j]*p
                         -ion_velocity_y_centered[i][j-1]*ion_pressure_centered[i][j-1])/DY;
            double divv = (ion_velocity_x_centered[i+1][j]-ion_velocity_x_centered[i-1][j])/(2*DX)
                         +(ion_velocity_y_centered[i][j+1]-ion_velocity_y_centered[i][j-1])/(2*DY);
            double heat = QI*n*(electron_velocity_x_centered[i][j]-ion_velocity_x_centered[i][j])*Ex_c
                         +QI*n*(electron_velocity_y_centered[i][j]-ion_velocity_y_centered[i][j])*Ey_c;
            new_p[i][j] -= DT*(fpx+fpy+GAMMA*p*divv - heat/n);
        }

    ion_density_centered    = new_n;
    ion_velocity_x_centered = new_vx;
    ion_velocity_y_centered = new_vy;
    ion_pressure_centered   = new_p;

    exchangeGhostCellsMPI(ion_density_centered,    "n",  local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(ion_velocity_x_centered, "vx", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(ion_velocity_y_centered, "vy", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(ion_pressure_centered,   "p",  local_NX, local_NY, rank, size);
}

double calculateReconnectionRateMPI(
    const std::vector<std::vector<double>>& Ex_staggered,
    const std::vector<std::vector<double>>& Ey_staggered,
    const std::vector<std::vector<double>>& Bx_staggered,
    const std::vector<std::vector<double>>& By_staggered,
    const std::vector<std::vector<double>>& Bz_centered,
    int gxi, int gxj)
{
    double loc_E = 0.0;
    int li = gxi - (rank%px)*(NX/px) + GHOST_CELLS;
    int lj = gxj - (rank/px)*(NY/py) + GHOST_CELLS;

    if (li >= GHOST_CELLS && li < local_NX-GHOST_CELLS &&
        lj >= GHOST_CELLS && lj < local_NY+GHOST_CELLS) {
        double Bx_v = 0.5*(Bx_staggered[li][lj]+Bx_staggered[li-1][lj]);
        double By_v = 0.5*(By_staggered[li][lj]+By_staggered[li][lj-1]);
        double Bz_v = Bz_centered[li][lj];
        double Bm   = std::sqrt(Bx_v*Bx_v+By_v*By_v+Bz_v*Bz_v);
        if (Bm > 1e-10) loc_E = std::abs(Ey_staggered[li][lj]);
    }

    double glob_E = 0.0;
    MPI_Reduce(&loc_E, &glob_E, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    return glob_E;
}

double calculatePoyntingFluxMPI(
    const std::vector<std::vector<double>>& Ex_staggered,
    const std::vector<std::vector<double>>& Ey_staggered,
    const std::vector<std::vector<double>>& Bz_centered)
{
    double loc = 0.0;
    for (int i = GHOST_CELLS; i < local_NX-GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < local_NY+GHOST_CELLS; ++j) {
            double Ex_c = (i < static_cast<int>(Ex_staggered.size())-1)
                          ? 0.5*(Ex_staggered[i][j]+Ex_staggered[i+1][j]) : Ex_staggered[i][j];
            double Ey_c = (j < static_cast<int>(Ey_staggered[0].size())-1)
                          ? 0.5*(Ey_staggered[i][j]+Ey_staggered[i][j+1]) : Ey_staggered[i][j];
            double Bz_v = Bz_centered[i][j];
            double Sx   =  Ey_c*Bz_v/MU_0;
            double Sy   = -Ex_c*Bz_v/MU_0;
            loc += std::sqrt(Sx*Sx+Sy*Sy) * DX*DY;
        }

    double glob = 0.0;
    MPI_Reduce(&loc, &glob, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank==0) std::cout << "Poynting flux: " << glob << "\n";
    return glob;
}

double computeAdaptiveTimestepMPI() {
    const double cfl = 0.5;
    double loc_max = 0.0;

    for (int i = GHOST_CELLS; i < local_NX-GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < local_NY+GHOST_CELLS; ++j) {
            double n  = std::max(ion_density_centered[i][j], 1e-10);
            double vm = std::sqrt(ion_velocity_x_centered[i][j]*ion_velocity_x_centered[i][j]
                                 +ion_velocity_y_centered[i][j]*ion_velocity_y_centered[i][j]);
            double Bx_c = (i < static_cast<int>(Bx_staggered.size())-1)
                          ? 0.5*(Bx_staggered[i][j]+Bx_staggered[i-1][j]) : Bx_staggered[i][j];
            double By_c = (j < static_cast<int>(By_staggered[0].size())-1)
                          ? 0.5*(By_staggered[i][j]+By_staggered[i][j-1]) : By_staggered[i][j];
            double vA = std::sqrt((Bx_c*Bx_c+By_c*By_c+Bz_centered[i][j]*Bz_centered[i][j])/(MU_0*n));
            loc_max = std::max(loc_max, std::max(vm, vA));
        }

    double glob_max = 0.0;
    MPI_Allreduce(&loc_max, &glob_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return cfl * std::min(DX,DY) / std::max(glob_max, 1e-10);
}

double calculateEnergyChangeMPI() {
    double loc = 0.0;
    exchangeGhostCellsMPI(Jx_staggered, "Jx", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(Jy_staggered, "Jy", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(Ex_staggered, "Ex", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(Ey_staggered, "Ey", local_NX, local_NY, rank, size);

    for (int i = GHOST_CELLS; i < local_NX-GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < local_NY+GHOST_CELLS; ++j) {
            double Jx_c = (i > 0 && i < static_cast<int>(Jx_staggered.size()))
                          ? 0.5*(Jx_staggered[i][j]+Jx_staggered[i-1][j]) : 0.0;
            double Ex_c = (i > 0 && i < static_cast<int>(Ex_staggered.size()))
                          ? 0.5*(Ex_staggered[i][j]+Ex_staggered[i-1][j]) : Ex_staggered[i][j];
            double Jy_c = (j > 0 && j < static_cast<int>(Jy_staggered[0].size()))
                          ? 0.5*(Jy_staggered[i][j]+Jy_staggered[i][j-1]) : 0.0;
            double Ey_c = (j > 0 && j < static_cast<int>(Ey_staggered[0].size()))
                          ? 0.5*(Ey_staggered[i][j]+Ey_staggered[i][j-1]) : Ey_staggered[i][j];
            loc += (Jx_c*Ex_c + Jy_c*Ey_c) * DX*DY;
        }

    double glob = 0.0;
    MPI_Reduce(&loc, &glob, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    return glob;
}

void calculateDiagnosticsMPI(double current_time) {
    std::vector<std::vector<double>> div_B(local_NX, std::vector<double>(local_NY+2*GHOST_CELLS,0));
    computeMagneticDivergenceMPI(Bx_staggered, By_staggered, Bz_centered, div_B,
                                  local_NX, local_NY, rank, size);

    auto phi_B  = computeMagneticScalarPotentialMPI(div_B, local_NX, local_NY,
                                                     multigrid_levels, rank, size);
    auto xp     = findXPointFromPotentialMPI(phi_B);
    int  gxi    = xp.first, gxj = xp.second;

    int glob_xi, glob_xj;
    MPI_Allreduce(&gxi, &glob_xi, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&gxj, &glob_xj, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    if (rank==0) std::cout << "Diagnostics at t=" << current_time << "\n";

    if (glob_xi != -1 && glob_xj != -1) {
        double rec_rate = calculateReconnectionRateMPI(Ex_staggered, Ey_staggered,
                                                        Bx_staggered, By_staggered,
                                                        Bz_centered, glob_xi, glob_xj);
        double inflow   = calculateInflowVelocityMPI(ion_velocity_x_centered,
                                                      ion_velocity_y_centered,
                                                      glob_xi, glob_xj,
                                                      local_NX, local_NY, rank, size);
        if (rank==0) {
            std::cout << "X-point: (" << glob_xi << "," << glob_xj << ")\n";
            std::cout << "Reconnection rate: " << rec_rate << "\n";
            std::cout << "Inflow velocity:   " << inflow   << "\n";
        }
    }

    double loc_Ee=0, loc_Eb=0, loc_Eth=0, loc_Ek=0;
    double loc_pmax=0, loc_pmin=std::numeric_limits<double>::max();

    for (int i = GHOST_CELLS; i < local_NX-GHOST_CELLS; ++i)
        for (int j = GHOST_CELLS; j < local_NY+GHOST_CELLS; ++j) {
            double Ex_c = (i < static_cast<int>(Ex_staggered.size())-1)
                          ? 0.5*(Ex_staggered[i][j]+Ex_staggered[i+1][j]) : Ex_staggered[i][j];
            double Ey_c = (j < static_cast<int>(Ey_staggered[0].size())-1)
                          ? 0.5*(Ey_staggered[i][j]+Ey_staggered[i][j+1]) : Ey_staggered[i][j];
            double Bx_c = (i > 0 && i < static_cast<int>(Bx_staggered.size()))
                          ? 0.5*(Bx_staggered[i][j]+Bx_staggered[i-1][j]) : Bx_staggered[i][j];
            double By_c = (j > 0 && j < static_cast<int>(By_staggered[0].size()))
                          ? 0.5*(By_staggered[i][j]+By_staggered[i][j-1]) : By_staggered[i][j];

            loc_Ee  += 0.5*EPS_0*(Ex_c*Ex_c+Ey_c*Ey_c)*DX*DY;
            loc_Eb  += 0.5/MU_0*(Bx_c*Bx_c+By_c*By_c+Bz_centered[i][j]*Bz_centered[i][j])*DX*DY;
            loc_Eth += ion_pressure_centered[i][j]/(GAMMA-1)*DX*DY;
            loc_pmax = std::max(loc_pmax, ion_pressure_centered[i][j]);
            loc_pmin = std::min(loc_pmin, ion_pressure_centered[i][j]);
        }

    for (size_t p = 0; p < particle_velocities.size(); ++p) {
        double vx_p = particle_velocities[p][0];
        double vy_p = particle_velocities[p][1];
        loc_Ek += 0.5*ME*(vx_p*vx_p+vy_p*vy_p);
    }

    double gEe,gEb,gEth,gEk,gpmax,gpmin;
    MPI_Reduce(&loc_Ee,  &gEe,  1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&loc_Eb,  &gEb,  1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&loc_Eth, &gEth, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&loc_Ek,  &gEk,  1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_pmax, &gpmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(&loc_pmin, &gpmin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);

    double poy = calculatePoyntingFluxMPI(Ex_staggered, Ey_staggered, Bz_centered);

    if (rank==0) {
        std::cout << "Ee="  << gEe  << " Eb=" << gEb
                  << " Ek=" << gEk  << " Eth=" << gEth
                  << " Epoy=" << poy << "\n";
        std::cout << "Pmax=" << gpmax << " Pmin=" << gpmin << "\n";
        electric_energy_history.push_back(gEe);
        magnetic_energy_history.push_back(gEb);
        kinetic_energy_history .push_back(gEk);
        thermal_energy_history .push_back(gEth);
        total_energy_history   .push_back(gEe+gEb+gEk+gEth);
    }
}

void calculateParticleCurrentMPI(
    std::vector<std::vector<double>>& Jx_staggered,
    std::vector<std::vector<double>>& Jy_staggered)
{
    Jx_staggered.assign(local_NX+1, std::vector<double>(local_NY+2*GHOST_CELLS, 0.0));
    Jy_staggered.assign(local_NX,   std::vector<double>(local_NY+2*GHOST_CELLS+1, 0.0));

    int sx = (rank%px)*(NX/px);
    int sy = (rank/px)*(NY/py);

    for (size_t p = 0; p < particle_positions.size(); ++p) {
        double x  = particle_positions [p][0];
        double y  = particle_positions [p][1];
        double vx = particle_velocities[p][0];
        double vy = particle_velocities[p][1];

        int i = static_cast<int>(x/DX - sx + GHOST_CELLS);
        int j = static_cast<int>(y/DY - sy + GHOST_CELLS);

        if (i >= 0 && i < local_NX+1 && j >= 0 && j < local_NY+2*GHOST_CELLS)
            Jx_staggered[i][j] += QE*vx;
        if (i >= 0 && i < local_NX && j >= 0 && j < local_NY+2*GHOST_CELLS+1)
            Jy_staggered[i][j] += QE*vy;
    }

    double norm = DX*DY;
    for (auto& row : Jx_staggered) for (auto& v : row) v /= norm;
    for (auto& row : Jy_staggered) for (auto& v : row) v /= norm;
}

void calculateFluidCurrent(
    std::vector<std::vector<double>>& Jx_staggered,
    std::vector<std::vector<double>>& Jy_staggered)
{
    Jx_staggered.assign(local_NX+1, std::vector<double>(local_NY+2*GHOST_CELLS, 0.0));
    Jy_staggered.assign(local_NX,   std::vector<double>(local_NY+2*GHOST_CELLS+1, 0.0));

    for (int i = GHOST_CELLS; i < local_NX-GHOST_CELLS+1; ++i)
        for (int j = GHOST_CELLS; j < local_NY-GHOST_CELLS+1; ++j) {
            if (ion_density_centered[i][j] <= 1e-10) continue;
            if (i < local_NX-GHOST_CELLS)
                Jx_staggered[i][j] = QI*ion_density_centered[i][j]*ion_velocity_x_centered[i][j];
            if (j < local_NY-GHOST_CELLS)
                Jy_staggered[i][j] = QI*ion_density_centered[i][j]*ion_velocity_y_centered[i][j];
        }
}

void calculateTotalCurrentMPI(
    std::vector<std::vector<double>>& Jx_staggered,
    std::vector<std::vector<double>>& Jy_staggered)
{
    std::vector<std::vector<double>> Jxp, Jyp, Jxf, Jyf;
    calculateParticleCurrentMPI(Jxp, Jyp);
    calculateFluidCurrent(Jxf, Jyf);

    Jx_staggered.assign(local_NX+1, std::vector<double>(local_NY+2*GHOST_CELLS, 0.0));
    Jy_staggered.assign(local_NX,   std::vector<double>(local_NY+2*GHOST_CELLS+1, 0.0));

    for (int i = 0; i < local_NX+1; ++i)
        for (int j = 0; j < local_NY+2*GHOST_CELLS; ++j)
            if (i < static_cast<int>(Jx_staggered.size()) &&
                j < static_cast<int>(Jx_staggered[i].size()))
                Jx_staggered[i][j] = Jxp[i][j] + Jxf[i][j];

    for (int i = 0; i < local_NX; ++i)
        for (int j = 0; j < local_NY+2*GHOST_CELLS+1; ++j)
            if (i < static_cast<int>(Jy_staggered.size()) &&
                j < static_cast<int>(Jy_staggered[i].size()))
                Jy_staggered[i][j] = Jyp[i][j] + Jyf[i][j];

    exchangeGhostCellsMPI(Jx_staggered, "Jx", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(Jy_staggered, "Jy", local_NX, local_NY, rank, size);
}

void initializeFieldsAndParticles() {
    initializeElectricFields(Ex_staggered, Ey_staggered, local_NX, local_NY);
    initializeFluids();
    initializeParticles();
    initializeElectronFields();

    // FIX 13: exchange individually, not via batch-by-value
    exchangeGhostCellsMPI(Ex_staggered,             "Ex", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(Ey_staggered,             "Ey", local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(ion_density_centered,     "n",  local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(ion_pressure_centered,    "p",  local_NX, local_NY, rank, size);
    exchangeGhostCellsMPI(electron_velocity_x_centered,"vex",local_NX,local_NY,rank,size);
    exchangeGhostCellsMPI(electron_velocity_y_centered,"vey",local_NX,local_NY,rank,size);
    exchangeGhostCellsMPI(electron_pressure_centered,  "Pe", local_NX,local_NY,rank,size);

    if (rank==0) std::cout << "Fields and particles initialised and synced.\n";
}

void timeLoop(const std::vector<WENOWeights>& weights,
              int rank, int size, int px, int py,
              std::vector<std::vector<double>>& vx,
              std::vector<std::vector<double>>& vy)
{
    double current_time  = 0.0;
    int    current_step  = 0;

    std::vector<std::vector<double>> gpp, gpv;

    while (current_time < TOTAL_SIMULATION_TIME) {
        // 1. Sync all fields
        exchangeGhostCellsMPI(Ex_staggered,             "Ex", local_NX, local_NY, rank, size);
        exchangeGhostCellsMPI(Ey_staggered,             "Ey", local_NX, local_NY, rank, size);
        exchangeGhostCellsMPI(Bz_centered,              "Bz", local_NX, local_NY, rank, size);
        exchangeGhostCellsMPI(Bx_staggered,             "Bx", local_NX, local_NY, rank, size);
        exchangeGhostCellsMPI(By_staggered,             "By", local_NX, local_NY, rank, size);
        exchangeGhostCellsMPI(Jx_staggered,             "Jx", local_NX, local_NY, rank, size);
        exchangeGhostCellsMPI(Jy_staggered,             "Jy", local_NX, local_NY, rank, size);
        exchangeGhostCellsMPI(ion_density_centered,     "n",  local_NX, local_NY, rank, size);
        exchangeGhostCellsMPI(ion_velocity_x_centered,  "vx", local_NX, local_NY, rank, size);
        exchangeGhostCellsMPI(ion_velocity_y_centered,  "vy", local_NX, local_NY, rank, size);
        exchangeGhostCellsMPI(ion_pressure_centered,    "p",  local_NX, local_NY, rank, size);
        exchangeGhostCellsMPI(electron_pressure_centered,"Pe", local_NX, local_NY, rank, size);

        // 2. Adaptive dt
        double local_dt = computeAdaptiveTimestepMPI();
        double dt;
        MPI_Allreduce(&local_dt, &dt, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);

        // 3. Inject particles
        injectParticles(rank, size, px, py, local_NY, DX, DY, GHOST_CELLS,
                        dt, injection_area, current_step,
                        particle_positions, particle_velocities);

        if (rank==0 && current_step % MONITOR_INTERVAL == 0) {
            gatherParticleDataMPI(particle_positions,  gpp);
            gatherParticleDataMPI(particle_velocities, gpv);
            std::cout << "Step " << current_step
                      << ": particles = " << gpp.size() << "\n";
        }

        // 4. Ion fluid
        updateIonDensity();
        updateIonVelocity();
        updateIonPressureMPI();
        updateIonFluid();

        // 5. Electron velocity
        updateElectronVelocity(electron_velocity_x_centered, electron_velocity_y_centered,
                               Ex_staggered, Ey_staggered, Bz_centered,
                               electron_pressure_centered, ion_density_centered,
                               local_NX, local_NY, rank, size);

        // 6. Currents
        calculateParticleCurrentMPI(Jx_staggered, Jy_staggered);
        calculateFluidCurrent(Jx_staggered, Jy_staggered);
        calculateTotalCurrentMPI(Jx_staggered, Jy_staggered);

        // 7. Fields
        updateFields(Ex_staggered, Ey_staggered, Bz_centered,
                     Jx_staggered, Jy_staggered, Bx_staggered, By_staggered,
                     vx, vy, electron_pressure_centered,
                     local_NX, local_NY, rank, size);
        updateElectricFieldCT(Ex_staggered, Ey_staggered,
                              Bx_staggered, By_staggered, Bz_centered,
                              vx, vy, electron_pressure_centered,
                              ion_density_centered, Jx_staggered, Jy_staggered,
                              local_NX, local_NY);

        // 8. Divergence cleaning
        auto div_E = computeDivergenceMPI(Ex_staggered, Ey_staggered);
        auto phi_E = solvePoissonMultigridMPI(div_E, local_NX, local_NY,
                                              multigrid_levels, "phi_E", rank, size);
        std::vector<std::vector<double>> div_B(local_NX, std::vector<double>(local_NY+2*GHOST_CELLS,0));
        computeMagneticDivergenceMPI(Bx_staggered, By_staggered, Bz_centered, div_B,
                                      local_NX, local_NY, rank, size);
        auto phi_B = solvePoissonMultigridMPI(div_B, local_NX, local_NY,
                                              multigrid_levels, "phi_B", rank, size);
        applyBorisCorrectionMPI(Bx_staggered, By_staggered, phi_B,
                                 local_NX, local_NY, rank, size);

        if (current_step % 100 == 0) {
            double magdiv = computeMagneticDivergenceMPI(Bx_staggered, By_staggered,
                                                          Bz_centered, div_B,
                                                          local_NX, local_NY, rank, size);
            if (rank==0) std::cout << "Step " << current_step << " |∇·B|=" << magdiv << "\n";
        }

        // 9. WENO
        applyWENO(Ex_staggered, weights, "Ex");
        applyWENO(Ey_staggered, weights, "Ey");
        applyWENO(Bz_centered,  weights, "Bz");

        // 10. Boris push
        borisPushParticlesMPI();

        // 11. Diagnostics
        if (current_step % DIAGNOSTIC_INTERVAL == 0) {
            auto xp = findXPointFromPotentialMPI(phi_B);
            calculateDiagnosticsMPI(current_time);
            double rec = calculateReconnectionRateMPI(Ex_staggered, Ey_staggered,
                                                       Bx_staggered, By_staggered,
                                                       Bz_centered,
                                                       xp.first, xp.second);
            if (rank==0) std::cout << "Reconnection rate: " << rec << "\n";
        }

        // 12. Poynting flux
        double poy = calculatePoyntingFluxMPI(Ex_staggered, Ey_staggered, Bz_centered);
        if (rank==0) std::cout << "Poynting flux: " << poy << "\n";

        // 13. Energy change
        double dW_loc = calculateEnergyChangeMPI();
        double dW;
        MPI_Allreduce(&dW_loc, &dW, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if (rank==0) std::cout << "ΔW = " << dW << "\n";

        current_time += dt;
        current_step++;
    }

    if (rank==0)
        std::cout << "Simulation complete. t=" << current_time
                  << " steps=" << current_step << "\n";
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    initializeMPI();

    if (rank==0)
        std::cout << "NX=" << NX << " NY=" << NY
                  << " px=" << px << " py=" << py << "\n";

    initializeCTGridStructure(local_NX, local_NY);

    assert(ion_density_centered.size()    == static_cast<size_t>(local_NX));
    assert(ion_density_centered[0].size() == static_cast<size_t>(local_NY+2*GHOST_CELLS));

    double B0_val     = 5.0e-9;
    double dm         = 7.8e22;
    double dcx        = NX*DX/2.0;
    double dcy        = NY*DY/2.0;
    double csY        = NY*DY/2.0;
    double csT        = 1.0;

    initializeSimulation(local_NX, local_NY, rank, size,
                         csY, csT, B0_val, dcx, dcy, dm);

    assert(ion_density_centered.size()    == static_cast<size_t>(local_NX));
    assert(ion_density_centered[0].size() == static_cast<size_t>(local_NY+2*GHOST_CELLS));

    int num_w = local_NX - 2*GHOST_CELLS;
    auto weights = precomputeWENOWeightsMPI(num_w);

    std::vector<std::vector<double>> vx(local_NX, std::vector<double>(local_NY+2*GHOST_CELLS, 0.0));
    std::vector<std::vector<double>> vy(local_NX, std::vector<double>(local_NY+2*GHOST_CELLS, 0.0));

    timeLoop(weights, rank, size, px, py, vx, vy);

    MPI_Finalize();
    return 0;
}
