#define _USE_MATH_DEFINES
#include <Eigen/Dense>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <iostream>
#include <algorithm>
#include <numeric>
#include <omp.h>
#include <chrono>
#include <iomanip>
#include <random>

using MatrixXd = Eigen::MatrixXd;
using VectorXd = Eigen::VectorXd;

// 逆误差函数
double inverse_erf(double x) {
    const double a = 0.147;
    x = std::clamp(x, -0.99999999, 0.99999999);
    double temp = log(1.0 - x * x);
    double sqrt_term = std::sqrt(std::pow((2.0 / (M_PI * a)) + 0.5*temp, 2) - temp / a);
    double res = sqrt_term - (2.0 / (M_PI * a)) - 0.5 * temp;
    return std::copysign(std::sqrt(res), x);
}

// Sobol低差异序列生成器
class SobolGenerator {
private:
    int dim_;
    size_t count_;
    std::vector<std::vector<uint32_t>> direction_numbers_;
    void initDirectionNumbers() {
        const std::vector<std::vector<uint32_t>> init_dir = {
            {1,1,1,1,1,1,1,1}, {1,3,1,3,1,3,1,3}, {1,3,7,1,3,7,1,3}, {1,3,7,15,1,3,7,15},
            {1,3,7,15,31,3,7,15}, {1,3,7,15,31,63,7,15}, {1,3,7,15,31,63,127,15}, {1,3,7,15,31,63,127,255}
        };
        direction_numbers_.resize(dim_);
        for (int i = 0; i < std::min(dim_, (int)init_dir.size()); ++i) {
            direction_numbers_[i] = init_dir[i];
        }
    }
public:
    explicit SobolGenerator(int dim) : dim_(dim), count_(0) {
        if (dim < 1) throw std::invalid_argument("维度必须大于0");
        initDirectionNumbers();
    }
    double next() {
        uint32_t c = 0;
        uint32_t v = count_;
        while (v & 1) { v >>= 1; c++; }
        double res = 0.0;
        int dim_idx = count_ % dim_;
        for (int i = 0; i < direction_numbers_[dim_idx].size(); ++i) {
            if (c < direction_numbers_[dim_idx].size()) {
                res += (direction_numbers_[dim_idx][c] & 1) * (1.0 / (1ULL << (i + 1)));
            }
        }
        count_++;
        return std::clamp(res, 0.0, 1.0 - 1e-10);
    }
};

// 逆威沙特分布
class InverseWishart {
private:
    static double sobol2Normal(SobolGenerator& gen) {
        double u = gen.next();
        return std::sqrt(2.0) * inverse_erf(2.0 * u - 1.0);
    }
    static double sobol2Chi2(SobolGenerator& gen, int k) {
        double chi2 = 0.0;
        for (int t = 0; t < k; ++t) chi2 += std::pow(sobol2Normal(gen), 2);
        return chi2;
    }
    static MatrixXd adaptiveRegularizePD(const MatrixXd& mat, double base_eps = 1e-8) {
        if (mat.rows() != mat.cols()) return mat;
        MatrixXd sym_mat = (mat + mat.transpose()) * 0.5;
        Eigen::SelfAdjointEigenSolver<MatrixXd> eig(sym_mat);
        double min_eig = eig.eigenvalues().minCoeff();
        double eps = std::max(base_eps, -min_eig + 1e-8);
        return sym_mat + MatrixXd::Identity(mat.rows(), mat.cols()) * eps;
    }
public:
    static MatrixXd sample(double nu, const MatrixXd& S, double residual_norm = 0.0) {
        int dim = S.rows();
        if (dim != S.cols()) throw std::invalid_argument("S必须为方阵");
        double nu_adjust = nu + std::tanh(residual_norm) * 5;
        if (nu_adjust <= dim - 1) nu_adjust = dim + 2;
        MatrixXd S_reg = adaptiveRegularizePD(S);
        Eigen::LLT<MatrixXd> llt_S(S_reg);
        if (llt_S.info() != Eigen::Success) throw std::runtime_error("Cholesky分解失败");
        MatrixXd L = llt_S.matrixL().solve(MatrixXd::Identity(dim, dim));
        int sobol_dim = dim * (dim + 1) / 2;
        SobolGenerator gen(sobol_dim);
        MatrixXd W = MatrixXd::Zero(dim, dim);
        for (int i = 0; i < dim; ++i) {
            W(i, i) = std::sqrt(sobol2Chi2(gen, static_cast<int>(nu_adjust - i)));
            for (int j = 0; j < i; ++j) W(i, j) = sobol2Normal(gen);
        }
        MatrixXd wishart = L * W * W.transpose() * L.transpose();
        return adaptiveRegularizePD(wishart).inverse();
    }
    static std::pair<double, MatrixXd> updatePosterior(double nu_prior, const MatrixXd& S_prior, const MatrixXd& innov, int N) {
        double nu_post = nu_prior + N;
        MatrixXd innov_cov = (innov * innov.transpose()) / N;
        MatrixXd S_post = S_prior + innov_cov;
        return {nu_post, S_post};
    }
};

// 子通道模型（完整修复版）
class SubchannelModel {
public:
    const int num_subchannels_ = 9;    // 9通道（3×3棒束）
    const int num_axial_nodes_ = 5;    // 5个轴向节点
    const int state_dim_full_ = 135;   // 9×5×3=135维状态
    const int obs_phys_dim_ = 5;       // 5类物理特征观测
    const double axial_step_ = 0.7;    // 轴向步长(m)
    const double cp_coolant_ = 4180;   // 冷却剂比热容(J/(kg·K))
    const double density_ = 700.0;     // 冷却剂密度(kg/m³)
    const double T_min = 550.0;        // 温度下限(K)
    const double T_max = 800.0;        // 温度上限(K)

    // 状态量索引枚举（每个通道×节点对应3个状态）
    enum StateOffset { T=0, G=1, CP=2 };

private:
    double mix_coeff_base_ = 0.02;     // 湍流混合系数β（LBE冷堆适配）

    // 通道分块（按物理关联性）
    std::vector<std::vector<int>> channel_blocks_ = {
        {0,1,2}, {3,4,5}, {6,7,8}
    };

    // 计算单块质量守恒残差
    VectorXd computeBlockMassResidual(const VectorXd& state, const std::vector<int>& block_channels) {
        VectorXd res(block_channels.size());
        #pragma omp parallel for
        for (int idx = 0; idx < block_channels.size(); ++idx) {
            int s = block_channels[idx];
            int base = getStateIndex(s, 0, G);  // 第0节点流量索引
            double flow_in = state(base);
            double total_flow_out = 0.0;
            for (int z = 1; z < num_axial_nodes_; ++z) {
                int flow_idx = getStateIndex(s, z, G);
                total_flow_out += state(flow_idx);
            }
            res(idx) = flow_in - total_flow_out / (num_axial_nodes_ - 1);
        }
        return res;
    }

public:
    SubchannelModel() {}

    // 计算状态索引（通道s，轴向节点z，状态类型offset）
    int getStateIndex(int channel, int axial_node, StateOffset offset) {
        if (channel < 0 || channel >= num_subchannels_ || axial_node < 0 || axial_node >= num_axial_nodes_) {
            throw std::out_of_range(
                "状态索引越界：channel=" + std::to_string(channel) + 
                ", axial_node=" + std::to_string(axial_node)
            );
        }
        return channel * num_axial_nodes_ * 3 + axial_node * 3 + offset;
    }

    // 生成基础状态向量（确保物理合理性）
    MatrixXd generateState(double mix_perturb = 0.0) {
        MatrixXd state(state_dim_full_, 1);
        SobolGenerator gen(20);
        double mix_factor = 1.0 + mix_perturb;
        for (int s = 0; s < num_subchannels_; ++s) {
            for (int z = 0; z < num_axial_nodes_; ++z) {
                // 温度：550-800K，轴向递增（输入参数扰动影响温度）
                int t_idx = getStateIndex(s, z, T);
                double T_val = T_min + 30.0 * z + 20.0 * gen.next() * mix_factor;
                state(t_idx, 0) = std::clamp(T_val, T_min, T_max);

                // 流量：1.0-1.5 kg/(m²·s)，受混合系数影响
                int g_idx = getStateIndex(s, z, G);
                state(g_idx, 0) = 1.0 + 0.5 * gen.next() * mix_factor;

                // 比热容：4180±5%（输入参数扰动轻微影响）
                int cp_idx = getStateIndex(s, z, CP);
                state(cp_idx, 0) = cp_coolant_ * (0.95 + 0.1 * gen.next()) * (1.0 + 0.02 * mix_perturb);
            }
        }
        return state;
    }

    // 并行计算质量守恒残差
    VectorXd computeMassResidual(const VectorXd& state) {
        VectorXd res(num_subchannels_);
        #pragma omp parallel for
        for (int b = 0; b < channel_blocks_.size(); ++b) {
            const auto& block = channel_blocks_[b];
            VectorXd block_res = computeBlockMassResidual(state, block);
            for (int idx = 0; idx < block.size(); ++idx) {
                res(block[idx]) = block_res(idx);
            }
        }
        return res;
    }

    // 生成物理特征观测（含探测噪声）
    MatrixXd generateObservation(const VectorXd& state) {
        VectorXd obs(obs_phys_dim_);
        #pragma omp parallel sections
        {
            #pragma omp section // 1. 湍流混合强度β梯度
            {
                int s0_z0_beta = getStateIndex(0, 0, G);
                int s0_z1_beta = getStateIndex(0, 1, G);
                double beta_axial = mix_coeff_base_ + 0.01 * (state(s0_z0_beta) - state(s0_z1_beta)) / axial_step_;
                SobolGenerator gen1(1);
                obs(0) = beta_axial + 0.005 * sobol2Normal(gen1);
            }
            #pragma omp section // 2. 通道间压力降梯度
            {
                int s0_z0_p = getStateIndex(0, 0, T);  // 用温度间接反映压力（简化）
                int s1_z0_p = getStateIndex(1, 0, T);
                double dp_center = (state(s0_z0_p) - 273.15) * 0.1;  // 温度→压力转换（简化模型）
                int s0_z1_p = getStateIndex(0, 1, T);
                int s1_z1_p = getStateIndex(1, 1, T);
                double dp_edge = (state(s0_z1_p) - 273.15) * 0.1;
                SobolGenerator gen2(1);
                obs(1) = (dp_center - dp_edge) / axial_step_ + 0.1 * sobol2Normal(gen2);
            }
            #pragma omp section // 3. 冷却剂熵产率 + 4. Pr修正项 + 5. 热物性偏差
            {
                // 提取所有温度状态（9×5=45个）
                VectorXd temp_T(45);
                int t_idx = 0;
                for (int s = 0; s < num_subchannels_; ++s) {
                    for (int z = 0; z < num_axial_nodes_; ++z) {
                        temp_T(t_idx++) = state(getStateIndex(s, z, T));
                    }
                }
                double T_avg = temp_T.mean();
                T_avg = std::clamp(T_avg, T_min, T_max);

                // 提取所有流量状态
                VectorXd flow_G(45);
                int g_idx = 0;
                for (int s = 0; s < num_subchannels_; ++s) {
                    for (int z = 0; z < num_axial_nodes_; ++z) {
                        flow_G(g_idx++) = state(getStateIndex(s, z, G));
                    }
                }
                double vel_avg = flow_G.mean() / density_;

                // 手动计算温度标准差（无偏估计）
                double mean_T = temp_T.mean();
                double sum_sq_diff = (temp_T.array() - mean_T).square().sum();
                double var_T = sum_sq_diff / (temp_T.size() - 1);
                double std_dev_T = std::sqrt(var_T);

                // 3. 熵产率（热力学公式）
                obs(2) = (density_ * cp_coolant_ * std::pow(std_dev_T, 2)) / std::pow(T_avg, 2);
                SobolGenerator gen3(1);
                obs(2) += 0.02 * obs(2) * sobol2Normal(gen3);

                // 4. Prandtl数修正项（NEA LBE手册标准Pr=0.015）
                double Pr_actual = 0.002 * (T_avg / 500.0);
                SobolGenerator gen4(1);
                obs(3) = Pr_actual / 0.015 + 0.01 * sobol2Normal(gen4);

                // 5. 比热容偏差
                VectorXd cp_vec(45);
                int cp_idx = 0;
                for (int s = 0; s < num_subchannels_; ++s) {
                    for (int z = 0; z < num_axial_nodes_; ++z) {
                        cp_vec(cp_idx++) = state(getStateIndex(s, z, CP));
                    }
                }
                double cp_avg = cp_vec.mean();
                SobolGenerator gen5(1);
                obs(4) = (cp_avg - cp_coolant_) / cp_coolant_ + 0.008 * sobol2Normal(gen5);
            }
        }
        return obs;
    }

    // 观测矩阵H（5×135）：物理特征→状态映射
    MatrixXd getObservationMatrix() {
        MatrixXd H = MatrixXd::Zero(obs_phys_dim_, state_dim_full_);
        // 1. β梯度：关联通道0的0/1节点流量
        int g0 = getStateIndex(0, 0, G);
        int g1 = getStateIndex(0, 1, G);
        H(0, g0) = 1.0 / axial_step_;
        H(0, g1) = -1.0 / axial_step_;

        // 2. 压力降梯度：关联通道0/1的0/1节点温度
        int t0_0 = getStateIndex(0, 0, T);
        int t1_0 = getStateIndex(1, 0, T);
        int t0_1 = getStateIndex(0, 1, T);
        int t1_1 = getStateIndex(1, 1, T);
        H(1, t0_0) = 0.1 / axial_step_;
        H(1, t1_0) = -0.1 / axial_step_;
        H(1, t0_1) = -0.1 / axial_step_;
        H(1, t1_1) = 0.1 / axial_step_;

        // 3-5. 其他观测的H映射（关联对应状态行）
        for (int s = 0; s < num_subchannels_; ++s) {
            for (int z = 0; z < num_axial_nodes_; ++z) {
                int t_idx = getStateIndex(s, z, T);
                int g_idx = getStateIndex(s, z, G);
                int cp_idx = getStateIndex(s, z, CP);
                H(2, t_idx) = 0.001;  // 熵产率关联温度
                H(3, t_idx) = 0.002;  // Pr修正项关联温度
                H(4, cp_idx) = 0.005; // 热物性偏差关联比热容
            }
        }
        return H;
    }

    // 获取高敏感状态行索引（温度+流量）
    std::vector<int> getHighSensitiveRows() {
        std::vector<int> rows;
        for (int s = 0; s < num_subchannels_; ++s) {
            for (int z = 0; z < num_axial_nodes_; ++z) {
                rows.push_back(getStateIndex(s, z, T));
                rows.push_back(getStateIndex(s, z, G));
            }
        }
        return rows;
    }

    double sobol2Normal(SobolGenerator& gen) {
        double u = gen.next();
        return std::sqrt(2.0) * inverse_erf(2.0 * u - 1.0);
    }
};

// 核心VB-IEKI并行框架
class VBEnKF_Subchannel_Parallel {
private:
    const int state_dim_ = 135;
    const int obs_dim_ = 5;
    int ensemble_size_;
    double nu_R_prior_;
    MatrixXd S_R_prior_;
    MatrixXd Q_base_;
    SubchannelModel model_;
    MatrixXd H_;
    const double residual_threshold_ = 5e-3;
    const double PICP_target_ = 0.95;
    const int enkfi_iters_ = 3;
    const double param_sigma_ = 0.5;
    const double residual_noise_scale_ = 0.05;
    const double inflation_ = 0.02;

    // Q变分近似更新（物理残差驱动）
    MatrixXd updateQVariational(const MatrixXd& X_f) {
        MatrixXd Q = Q_base_;
        double avg_res_norm = 0.0;
        #pragma omp parallel for reduction(+:avg_res_norm)
        for (int i = 0; i < ensemble_size_; ++i) {
            avg_res_norm += model_.computeMassResidual(X_f.col(i)).norm();
        }
        avg_res_norm /= ensemble_size_;
        double scale = std::min(10.0, 1.0 + 5.0 * avg_res_norm); 

        // 高敏感状态方差放大
        std::vector<int> high_sens = model_.getHighSensitiveRows();
        #pragma omp parallel for
        for (int row : high_sens) {
            Q(row, row) *= scale;
        }
        return regularizePD(Q);
    }

    // 物理约束投影（温度/流量边界）
    MatrixXd applyPhysProjection(const MatrixXd& X) {
        MatrixXd X_proj = X;
        #pragma omp parallel for
        for (int i = 0; i < X.cols(); ++i) {
            VectorXd state = X.col(i);
            // 温度约束：[T_min, T_max]
            for (int s = 0; s < model_.num_subchannels_; ++s) {
                for (int z = 0; z < model_.num_axial_nodes_; ++z) {
                    int t_idx = model_.getStateIndex(s, z, SubchannelModel::T);
                    state(t_idx) = std::clamp(state(t_idx), model_.T_min, model_.T_max);
                }
            }
            /* 质量守恒约束：残差超阈值则调整流量
            VectorXd mass_res = model_.computeMassResidual(state);
            if (mass_res.norm() > residual_threshold_) {
                VectorXd flow_G(45);
                int g_idx = 0;
                for (int s = 0; s < model_.num_subchannels_; ++s) {
                    for (int z = 0; z < model_.num_axial_nodes_; ++z) {
                        flow_G(g_idx++) = state(model_.getStateIndex(s, z, SubchannelModel::G));
                    }
                }
                double avg_flow = flow_G.mean();
                for (int s = 0; s < model_.num_subchannels_; ++s) {
                    for (int z = 0; z < model_.num_axial_nodes_; ++z) {
                        int flow_idx = model_.getStateIndex(s, z, SubchannelModel::G);
                        state(flow_idx) = avg_flow * (1 + 0.05 * mass_res(s));
                    }
                }
            }*/
            X_proj.col(i) = state;
        }
        return X_proj;
    }

    // 协方差矩阵正则化（保证正定）
    MatrixXd regularizePD(const MatrixXd& mat, double eps = 1e-8) {
        MatrixXd sym_mat = (mat + mat.transpose()) * 0.5;
        Eigen::SelfAdjointEigenSolver<MatrixXd> eig(sym_mat);
        VectorXd eig_vals = eig.eigenvalues();
        for (int i = 0; i < eig_vals.size(); ++i) {
            eig_vals(i) = std::max(eig_vals(i), eps);
        }
        return eig.eigenvectors() * eig_vals.asDiagonal() * eig.eigenvectors().transpose();
    }

    // 计算PICP/PINAW指标
    std::pair<double, double> calculatePICP_PINAW(const MatrixXd& X_a, const VectorXd& y_true) {
        int N = X_a.cols();
        int covered = 0;
        double total_width = 0.0;
        MatrixXd Y_pred = H_ * X_a;
        double y_range = y_true.maxCoeff() - y_true.minCoeff();
        if (y_range < 1e-6) y_range = 1.0;  // 避免除以零

        #pragma omp parallel for reduction(+:covered, total_width)
        for (int i = 0; i < obs_dim_; ++i) {
            VectorXd pred_i = Y_pred.row(i);
            std::sort(pred_i.data(), pred_i.data() + pred_i.size());
            int idx2_5 = static_cast<int>(N * 0.025);
            int idx97_5 = static_cast<int>(N * 0.975);
            idx2_5 = std::max(0, std::min(N-1, idx2_5));
            idx97_5 = std::max(0, std::min(N-1, idx97_5));
            double q2_5 = pred_i(idx2_5);
            double q97_5 = pred_i(idx97_5);
            total_width += (q97_5 - q2_5);
            if (y_true(i) >= q2_5 && y_true(i) <= q97_5) covered++;
        }

        double PICP = static_cast<double>(covered) / obs_dim_;
        double PINAW = total_width / (obs_dim_ * y_range);
        return {PICP, PINAW};
    }

public:
    VBEnKF_Subchannel_Parallel(int ens_size, double nu_R, const MatrixXd& S_R, const MatrixXd& Q_base)
        : ensemble_size_(ens_size), nu_R_prior_(nu_R), S_R_prior_(S_R), Q_base_(Q_base) {
        if (ensemble_size_ < 10) throw std::invalid_argument("集合数≥10");
        H_ = model_.getObservationMatrix();
        omp_set_num_threads(std::min(omp_get_max_threads(), 8));  // 自适应线程数
    }

    // 核心同化步骤
    std::pair<MatrixXd, MatrixXd> step(const MatrixXd& X_prev, const VectorXd& y_obs, double bias_factor = 1.0) {
        auto start = std::chrono::high_resolution_clock::now();

        // 1. 预测步：基于上一时刻状态演化 + 独立随机噪声
        MatrixXd X_f(state_dim_, ensemble_size_);
        
        // 获取高敏感行，用于针对性加噪
        std::vector<int> sensitive_rows = model_.getHighSensitiveRows();

        #pragma omp parallel for
        for (int i = 0; i < ensemble_size_; ++i) {
            // 【修改点1】使用 std::mt19937 并以 i 为种子，确保每个线程噪声不同
            unsigned int seed = i + std::chrono::system_clock::now().time_since_epoch().count();
            std::mt19937 rng(seed);
            std::normal_distribution<double> normal_dist(0.0, 1.0);
            std::normal_distribution<double> param_dist(0.0, param_sigma_);

            VectorXd base_state = X_prev.col(i); // 【修改点2】基于上一步演化，而不是 generateState 重新生成

            // 输入参数不确定性：混合系数/物性扰动（过程噪声的一部分）
            double mix_perturb = param_dist(rng);
            double temp_factor = 1.0 + 0.02 * mix_perturb;
            double flow_factor = 1.0 + 0.05 * mix_perturb;
            double cp_factor = 1.0 + 0.01 * mix_perturb;
            for (int s = 0; s < model_.num_subchannels_; ++s) {
                for (int z = 0; z < model_.num_axial_nodes_; ++z) {
                    int t_idx = model_.getStateIndex(s, z, SubchannelModel::T);
                    int g_idx = model_.getStateIndex(s, z, SubchannelModel::G);
                    int cp_idx = model_.getStateIndex(s, z, SubchannelModel::CP);
                    base_state(t_idx) *= temp_factor;
                    base_state(g_idx) *= flow_factor;
                    base_state(cp_idx) *= cp_factor;
                }
            }

            VectorXd noise = VectorXd::Zero(state_dim_);
            for (int row = 0; row < state_dim_; ++row) {
                // 读取 Q_base 对角线元素作为方差基准
                double sigma = std::sqrt(Q_base_(row, row));
                noise(row) = sigma * normal_dist(rng);
            }

            // 数值不确定性：守恒残差驱动的噪声（过程噪声的一部分）
            VectorXd mass_res = model_.computeMassResidual(base_state);
            for (int s = 0; s < model_.num_subchannels_; ++s) {
                for (int z = 0; z < model_.num_axial_nodes_; ++z) {
                    int flow_idx = model_.getStateIndex(s, z, SubchannelModel::G);
                    noise(flow_idx) += residual_noise_scale_ * mass_res(s);
                }
            }

            // 对敏感变量（温度/流量）额外增加扰动，防止坍缩
            for(int row : sensitive_rows) {
                 noise(row) *= 1.5; 
            }

            X_f.col(i) = base_state + noise;
        }

        // Q 根据当前的物理残差进行膨胀 (Inflation)
        MatrixXd Q = updateQVariational(X_f); 

        // 2. 预测集合已包含过程噪声，在迭代更新中再行估计协方差

        // 3-5. VB-ENKF + ENKFI 迭代反演更新
        MatrixXd X_iter = X_f;
        MatrixXd R = S_R_prior_;
        double nu_R_iter = nu_R_prior_;
        MatrixXd S_R_iter = S_R_prior_;
        double nu_R_post = nu_R_prior_;
        MatrixXd S_R_post = S_R_prior_;
        for (int iter = 0; iter < enkfi_iters_; ++iter) {
            VectorXd X_iter_mean = X_iter.rowwise().mean();
            MatrixXd X_iter_prime = X_iter.colwise() - X_iter_mean;
            MatrixXd P_iter = (X_iter_prime * X_iter_prime.transpose()) / (ensemble_size_ - 1);
            P_iter += Q * 0.1;

            MatrixXd Y_iter(obs_dim_, ensemble_size_);
            #pragma omp parallel for
            for (int i = 0; i < ensemble_size_; ++i) {
                Y_iter.col(i) = H_ * X_iter.col(i);
            }
            MatrixXd innov = y_obs.replicate(1, ensemble_size_) - Y_iter;
            double innov_norm = innov.norm() / innov.size();

            std::tie(nu_R_post, S_R_post) = InverseWishart::updatePosterior(nu_R_iter, S_R_iter, innov, ensemble_size_);
            R = InverseWishart::sample(nu_R_post, S_R_post, innov_norm);

            MatrixXd K = P_iter * H_.transpose() * (H_ * P_iter * H_.transpose() + R).inverse();
            double damp = 1.0 / static_cast<double>(iter + 1);
            K *= bias_factor * damp;

            #pragma omp parallel for
            for (int i = 0; i < ensemble_size_; ++i) {
                VectorXd dx = K * innov.col(i);
                for (int row : sensitive_rows) {
                    X_iter(row, i) += dx(row);
                }
            }

            VectorXd mean_iter = X_iter.rowwise().mean();
            X_iter = mean_iter.replicate(1, ensemble_size_) + (X_iter.colwise() - mean_iter) * (1.0 + inflation_);

            nu_R_iter = nu_R_post;
            S_R_iter = S_R_post;
        }
        MatrixXd X_a = X_iter;

        // 6. 物理投影 (只做截断)
        X_a = applyPhysProjection(X_a);

        // 7. 更新先验
        nu_R_prior_ = nu_R_post;
        S_R_prior_ = S_R_post;

        // ... [计时代码不变] ...
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end - start;
        std::cout << "并行化单步耗时: " << std::fixed << std::setprecision(6) << elapsed.count() << "s" << std::endl;

        return {X_a, R};
    }

    // 不确定性量化+结果输出
    void quantifyUncertainty(const MatrixXd& X_a, const VectorXd& y_true) {
        const int N = X_a.cols();
        VectorXd mean = X_a.rowwise().mean();
        VectorXd std = ((X_a.colwise() - mean).array().square().rowwise().sum() / (N-1)).sqrt();

        // 提取所有通道温度统计
        std::cout << "\n===== 9通道温度不确定性量化结果 =====" << std::endl;
        std::cout << "温度单位：°C（已转换自K）" << std::endl;
        for (int s = 0; s < model_.num_subchannels_; ++s) {
            std::cout << "\n通道" << s+1 << "温度统计：" << std::endl;
            for (int z = 0; z < model_.num_axial_nodes_; ++z) {
                int t_idx = model_.getStateIndex(s, z, SubchannelModel::T);
                double T_mean = mean(t_idx) - 273.15;
                double T_std = std(t_idx);
                double T_low = T_mean - 2 * T_std;
                double T_high = T_mean + 2 * T_std;
                std::cout << "  轴向节点" << z+1 << ": 均值=" << std::fixed << std::setprecision(2) << T_mean 
                          << " °C, 95%置信区间=[" << T_low << ", " << T_high << "] °C" << std::endl;
            }
        }

        // 计算最高温度统计
        VectorXd T_all = mean.segment(0, 45);  // 所有温度状态
        double max_T_mean = T_all.maxCoeff() - 273.15;
        double max_T_std = std.segment(0, 45).maxCoeff();
        std::cout << "\n===== 全局温度统计 =====" << std::endl;
        std::cout << "最高冷却剂温度均值: " << std::fixed << std::setprecision(2) << max_T_mean << " °C" << std::endl;
        std::cout << "最高温度95%置信区间: [" << max_T_mean - 2*max_T_std << ", " << max_T_mean + 2*max_T_std << "] °C" << std::endl;

        // PICP/PINAW指标
        auto [PICP, PINAW] = calculatePICP_PINAW(X_a, y_true);
        std::cout << "\n===== 不确定性校准指标 =====" << std::endl;
        std::cout << "PICP（覆盖概率）: " << std::fixed << std::setprecision(3) << PICP << " (目标: " << PICP_target_ << ")" << std::endl;
        std::cout << "PINAW（区间宽度）: " << std::fixed << std::setprecision(3) << PINAW << std::endl;
    }

    double sobol2Normal(SobolGenerator& gen) {
        double u = gen.next();
        return std::sqrt(2.0) * inverse_erf(2.0 * u - 1.0);
    }
};

// 主函数（测试入口）
int main() {
    try {
        const int ens_size = 50;
        MatrixXd S_R = MatrixXd::Identity(5, 5) * 0.1;
        // 【建议】Q_base 初始化小一点，让 step 里的残差驱动去放大它
        MatrixXd Q_base = MatrixXd::Identity(135, 135) * 0.1; 

        VBEnKF_Subchannel_Parallel framework(ens_size, 20.0, S_R, Q_base);
        SubchannelModel model;

        // 初始化集合 (X_prev)
        MatrixXd X_prev(135, ens_size);
        // 这里可以用 Sobol 做初始分布，因为是在外部串行生成的，或者并行加独立种子
        #pragma omp parallel for
        for (int i = 0; i < ens_size; ++i) {
            // 初始化阶段给一个较大的随机扰动，让集合散开
            unsigned int seed = i; 
            std::mt19937 rng(seed);
            std::normal_distribution<double> dist(0.0, 1.0);
            
            // 使用 generateState 作为一个合理的物理均值，然后叠加扰动
            VectorXd mean_state = model.generateState(0.0).col(0);
            VectorXd init_noise = VectorXd::Zero(135);
            
            // 手动给温度和流量加扰动
            for(int j=0; j<135; ++j) {
                if (j % 3 == SubchannelModel::T) init_noise(j) = 10.0 * dist(rng); // 温度 +/- 10度
                else if (j % 3 == SubchannelModel::G) init_noise(j) = 0.1 * dist(rng); // 流量 +/- 0.1
            }
            
            X_prev.col(i) = mean_state + init_noise;
        }

        VectorXd y_obs = model.generateObservation(X_prev.col(0)); // 模拟观测

        auto [X_a, R] = framework.step(X_prev, y_obs, 1.0);

        std::cout << "\n===== 框架运行状态 =====" << std::endl;
        std::cout << "观测噪声协方差R的迹: " << std::fixed << std::setprecision(3) << R.trace() << std::endl;
        framework.quantifyUncertainty(X_a, y_obs);

    } catch (const std::exception& e) {
        std::cerr << "\n运行异常: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
