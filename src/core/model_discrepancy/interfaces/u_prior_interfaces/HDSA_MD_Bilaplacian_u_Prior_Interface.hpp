/***********************************************************************
 HdsaLib - A library for
Hyper-differential Sensitivity
Analysis

 Questions? Contact Joseph
Hart (joshart@sandia.gov)
************************************************************************/

#ifndef HDSA_MD_BILAPLACIAN_U_PRIOR_INTERFACE_HPP
#define HDSA_MD_BILAPLACIAN_U_PRIOR_INTERFACE_HPP

#include "HDSA_Linear_Algebra.hpp"
#include "HDSA_Linear_Operator.hpp"
#include "HDSA_MD_Data_Interface.hpp"
#include "HDSA_MD_Determine_u_Hyperparameters_Decl.hpp"
#include "HDSA_MD_Scaled_u_Prior_Interface.hpp"
#include "HDSA_MD_u_Hyperparameter_Interface.hpp"
#include "HDSA_Sparse_Matrix.hpp"
#include "HDSA_Sparse_Matrix_Solver.hpp"
#include "HDSA_Sparse_Matrix_Sqrt.hpp"
#include "HDSA_Timer.hpp"

namespace HDSA
{

template <class RealT> class MD_Bilaplacian_u_Prior_Interface : public HDSA::MD_Scaled_u_Prior_Interface<RealT>
{

  private:
    const HDSA::Ptr<HDSA::Sparse_Matrix<RealT>> S_;
    const HDSA::Ptr<HDSA::Sparse_Matrix<RealT>> M_;
    const HDSA::Ptr<HDSA::MD_Data_Interface<RealT>> data_interface_;
    const HDSA::Ptr<HDSA::MD_u_Hyperparameter_Interface<RealT>> u_hyperparam_interface_;
    const HDSA::Ptr<HDSA::Sparse_Matrix<RealT>> D_;
    bool use_direct_solvers_;
    int verbosity_;
    bool use_incomplete_prec_;
    std::ostream &out_stream_;
    int shifted_ilu_level_of_fill_;
    RealT shifted_ilu_relative_threshold_;
    HDSA::Ptr<HDSA::MD_Determine_u_Hyperparameters<RealT>> determine_u_hyperparams_;
    RealT beta_u_;
    HDSA::Ptr<HDSA::Vector<RealT>> M_lumped_;
    HDSA::Ptr<HDSA::Sparse_Matrix<RealT>> E_u_;
    HDSA::Ptr<HDSA::Sparse_Matrix_Solver<RealT>> E_u_solver_;
    HDSA::Ptr<HDSA::Sparse_Matrix<RealT>> W_u_acute_;
    std::vector<RealT> scalars_;
    std::vector<HDSA::Ptr<HDSA::Sparse_Matrix_Solver<RealT>>> W_u_acute_plus_scalar_M_u_solver_;
    std::vector<HDSA::Ptr<HDSA::Sparse_Matrix_Sqrt<RealT>>> W_u_acute_plus_scalar_M_u_sqrt_;
    HDSA::Ptr<HDSA::Sparse_Matrix_Solver<RealT>> M_u_solver_;
    HDSA::Ptr<HDSA::Sparse_Matrix_Sqrt<RealT>> M_u_sqrt_;
    HDSA::Ptr<HDSA::Timer<RealT>> timer_;

  public:
    void Apply_M_u(HDSA::Vector<RealT> &u_out, const HDSA::Vector<RealT> &u_in) const override
    {
        M_->Apply(u_out, u_in);
    }

    void Apply_W_u_Acute_Inverse(HDSA::Vector<RealT> &u_out, const HDSA::Vector<RealT> &u_in) const override
    {
        HDSA::Ptr<HDSA::Vector<RealT>> u_tmp1 = u_in.Clone();
        Apply_E_u_Inverse(*u_tmp1, u_in);
        HDSA::Ptr<HDSA::Vector<RealT>> u_tmp2 = u_in.Clone();
        Apply_M_u(*u_tmp2, *u_tmp1);
        Apply_E_u_Inverse(u_out, *u_tmp2);
    }

    void Apply_W_u_Acute_Plus_scalar_M_u_Inverse(HDSA::Vector<RealT> &u_out, const HDSA::Vector<RealT> &u_in, const RealT &scalar) const override
    {
        int i = -1;
        for (long unsigned int k = 0; k < scalars_.size(); k++)
        {
            if (std::abs(scalars_[k] - scalar) < 1.e-12)
            {
                i = k;
                break;
            }
        }

        if (i < 0)
        {
            out_stream_ << "scalar input is: " << scalar << " but the precomputed scalars are: ";
            for (const auto &x : scalars_)
            {
                out_stream_ << x << ' ';
            }
            out_stream_ << std::endl;
            HDSA_TEST_FOR_EXCEPTION(true, std::logic_error,
                                    "Error in HDSA::MD_Bilaplacian_u_Prior_Interface::Apply_W_u_Acute_Plus_scalar_M_u_Inverse: scalar has "
                                    "not been set by Precompute_W_u_Plus_scalar_M_u_Data"
                                        << std::endl);
        }

        if (verbosity_ > 2)
        {
            timer_->Start_Timer();
        }
        std::string output_message = W_u_acute_plus_scalar_M_u_solver_[i]->Apply_A_Inverse(u_out, u_in);
        if (verbosity_ > 2)
        {
            RealT elapsed_time = timer_->End_Timer();
            out_stream_ << output_message << " in " << elapsed_time << " seconds." << std::endl;
        }
    }

    void Sample_with_Covariance_W_u_Acute_Inverse(HDSA::MultiVector<RealT> &samples) const override
    {
        int num_samples = samples.Number_of_Vectors();
        for (int k = 0; k < num_samples; k++)
        {
            HDSA::Ptr<HDSA::Vector<RealT>> omega = samples[k]->Clone();
            omega->Randomize_Standard_Normal();
            HDSA::Ptr<HDSA::Vector<RealT>> vec = samples[k]->Clone();
            std::string output_message = M_u_sqrt_->Matrix_Sqrt_Apply(*vec, *omega);
            if (verbosity_ > 3)
            {
                RealT elapsed_time = timer_->End_Timer();
                out_stream_ << output_message << " in " << elapsed_time << " seconds." << std::endl;
            }
            Apply_E_u_Inverse(*samples[k], *vec);
        }
    }

    void Sample_with_Covariance_W_u_Acute_Plus_scalar_M_u_Inverse(HDSA::MultiVector<RealT> &samples, const RealT &scalar) const override
    {
        int i = -1;
        for (long unsigned int k = 0; k < scalars_.size(); k++)
        {
            if (std::abs(scalars_[k] - scalar) < 1.e-12)
            {
                i = k;
                break;
            }
        }

        if (i < 0)
        {
            out_stream_ << "scalar input is: " << scalar << " but the precomputed scalars are: ";
            for (const auto &x : scalars_)
            {
                out_stream_ << x << ' ';
            }
            out_stream_ << std::endl;
            HDSA_TEST_FOR_EXCEPTION(true, std::logic_error,
                                    "Error in "
                                    "HDSA::MD_Bilaplacian_u_Prior_Interface::Sample_with_Covariance_W_u_Acute_Plus_"
                                    "scalar_M_u_Inverse: scalar has not been set by Precompute_W_u_Plus_scalar_M_u_Data"
                                        << std::endl);
        }

        HDSA::Ptr<HDSA::Vector<RealT>> vec_rand = samples[0]->Clone();
        HDSA::Ptr<HDSA::Vector<RealT>> vec = samples[0]->Clone();
        for (int s = 0; s < samples.Number_of_Vectors(); s++)
        {
            vec_rand->Randomize_Standard_Normal();
            if (verbosity_ > 2)
            {
                timer_->Start_Timer();
            }
            std::string output_message = W_u_acute_plus_scalar_M_u_sqrt_[i]->Matrix_Sqrt_Apply(*vec, *vec_rand);
            if (verbosity_ > 2)
            {
                RealT elapsed_time = timer_->End_Timer();
                out_stream_ << output_message << " in " << elapsed_time << " seconds." << std::endl;
            }
            Apply_W_u_Acute_Plus_scalar_M_u_Inverse(*samples[s], *vec, scalar);
        }
    }

    void Precompute_W_u_Plus_scalar_M_u_Data(RealT &scalar) override
    {
        RealT scalar_shift = scalar * u_hyperparam_interface_->Get_alpha_u();
        scalars_.push_back(scalar_shift);

        HDSA::Ptr<HDSA::Linear_Operator<RealT>> A_op = HDSA::makePtr<Shifted_Bilaplacian_Operator<RealT>>(this, scalar_shift);
        A_op->Set_Symmetric();
        std::string A_solver_message = "W_u_acute_plus_scalar_M_u_Inverse";
        HDSA::Ptr<HDSA::Sparse_Matrix_Solver<RealT>> A_solver = HDSA::makePtr<HDSA::Sparse_Matrix_Solver<RealT>>(A_op, verbosity_, out_stream_, A_solver_message);
        std::string A_sqrt_solver_message = "W_u_acute_plus_scalar_M_u_Sqrt";
        HDSA::Ptr<HDSA::Sparse_Matrix_Sqrt<RealT>> A_sqrt = HDSA::makePtr<HDSA::Sparse_Matrix_Sqrt<RealT>>(A_op, A_sqrt_solver_message);

        if (use_incomplete_prec_)
        {
            HDSA::Ptr<HDSA::Sparse_Matrix<RealT>> A = W_u_acute_->Clone();
            A->Set(*W_u_acute_);
            A->Scaled_Plus(scalar_shift, *M_);
            A->Set_Symmetric();
            if (verbosity_ > 2)
            {
                timer_->Start_Timer();
            }
            HDSA::Ptr<HDSA::Incomplete_Chol_Factor<RealT>> L =
                A->Get_Incomplete_Chol_Factor(shifted_ilu_level_of_fill_, shifted_ilu_relative_threshold_);
            A_solver->Set_Incomplete_Factor(L);
            A_sqrt->Set_Incomplete_Factor(L);
            if (verbosity_ > 2)
            {
                RealT elaped_time = timer_->End_Timer();
                out_stream_ << "Shifted W_u_acute incomplete factorization took " << elaped_time << " seconds." << std::endl;
            }
        }

        W_u_acute_plus_scalar_M_u_solver_.push_back(A_solver);
        W_u_acute_plus_scalar_M_u_sqrt_.push_back(A_sqrt);
    }

    MD_Bilaplacian_u_Prior_Interface(const HDSA::Ptr<HDSA::Sparse_Matrix<RealT>> &S, const HDSA::Ptr<HDSA::Sparse_Matrix<RealT>> &M, const HDSA::Ptr<HDSA::MD_Data_Interface<RealT>> &data_interface,
                                     const HDSA::Ptr<HDSA::MD_u_Hyperparameter_Interface<RealT>> &u_hyperparam_interface, const HDSA::Ptr<HDSA::Sparse_Matrix<RealT>> &D = HDSA::nullPtr,
                                     const bool use_direct_solvers = false, const int verbosity = 0, const bool use_incomplete_prec = true, std::ostream &out_stream = std::cout,
                                     const int shifted_ilu_level_of_fill = 0, const RealT shifted_ilu_relative_threshold = 1.0)
        : HDSA::MD_Scaled_u_Prior_Interface<RealT>(u_hyperparam_interface->Get_alpha_u()), S_(S), M_(M), data_interface_(data_interface), u_hyperparam_interface_(u_hyperparam_interface), D_(D),
          use_direct_solvers_(use_direct_solvers), verbosity_(verbosity), use_incomplete_prec_(use_incomplete_prec), out_stream_(out_stream),
          shifted_ilu_level_of_fill_(shifted_ilu_level_of_fill), shifted_ilu_relative_threshold_(shifted_ilu_relative_threshold)
    {
        timer_ = HDSA::makePtr<HDSA::Timer<RealT>>(out_stream_);

        M_->Set_Symmetric();
        std::string M_solver_message = "M_u_Inverse";
        M_u_solver_ = M_->Get_Sparse_Matrix_Solver(use_direct_solvers_, verbosity_, out_stream_, M_solver_message);
        std::string M_sqrt_solver_message = "M_u_Sqrt";
        M_u_sqrt_ = HDSA::makePtr<HDSA::Sparse_Matrix_Sqrt<RealT>>(M_, M_sqrt_solver_message);
        if (use_incomplete_prec_)
        {
            if (verbosity_ > 3)
            {
                timer_->Start_Timer();
            }
            HDSA::Ptr<HDSA::Incomplete_Chol_Factor<RealT>> L = M_->Get_Incomplete_Chol_Factor();
            M_u_solver_->Set_Incomplete_Factor(L);
            M_u_sqrt_->Set_Incomplete_Factor(L);
            if (verbosity_ > 3)
            {
                RealT elaped_time = timer_->End_Timer();
                out_stream_ << "M_u incomplete factorization took " << elaped_time << " seconds." << std::endl;
            }
        }

        if (HDSA::Ptr<const HDSA::Transient_Vector<RealT>> u_opt_trans = HDSA::dynamicPtrCast<const HDSA::Transient_Vector<RealT>>(data_interface_->Get_u_opt()))
        {
            M_lumped_ = data_interface_->Extract_State_Component(*(*u_opt_trans)[0], u_hyperparam_interface_->Get_Component_ID())->Clone();
        }
        else
        {
            M_lumped_ = data_interface_->Extract_State_Component(*data_interface_->Get_u_opt(), u_hyperparam_interface_->Get_Component_ID())->Clone();
        }
        HDSA::Ptr<HDSA::Vector<RealT>> u_tmp = M_lumped_->Clone();
        u_tmp->Set_Scalar(1.0);
        M_->Apply(*M_lumped_, *u_tmp);

        E_u_ = M_->Clone();
        determine_u_hyperparams_ = HDSA::makePtr<HDSA::MD_Determine_u_Hyperparameters<RealT>>(data_interface_, u_hyperparam_interface_);

        if (u_hyperparam_interface_->Get_beta_u() == 0.0)
        {
            HDSA_TEST_FOR_EXCEPTION(true, std::logic_error, "Error in HDSA::MD_Numeric_Bilaplacian_u_Prior_Interface: The value of beta_u must be specificed" << std::endl);
        }
        Set_beta_u(u_hyperparam_interface_->Get_beta_u());

        if (!u_hyperparam_interface_->Is_Transient())
        {
            if (u_hyperparam_interface_->Get_alpha_u() == 0.0)
            {
                determine_u_hyperparams_->Determine_alpha_u(this);
            }
            this->Set_alpha_u(u_hyperparam_interface_->Get_alpha_u());
        }

        if (u_hyperparam_interface_->Get_alpha_d() == 0.0)
        {
            determine_u_hyperparams_->Determine_alpha_d(this);
        }
    }

    virtual ~MD_Bilaplacian_u_Prior_Interface()
    {
    }

    void Set_beta_u(RealT beta_u_new)
    {
        beta_u_ = beta_u_new;
        E_u_->Set(*M_);
        E_u_->Scaled_Plus(beta_u_new, *S_);
        if (D_ != HDSA::nullPtr)
        {
            E_u_->Scaled_Plus(1.0, *D_);
        }

        E_u_->Set_Symmetric();
        std::string A_solver_message = "E_u_Inverse";
        E_u_solver_ = E_u_->Get_Sparse_Matrix_Solver(use_direct_solvers_, verbosity_, out_stream_, A_solver_message);
        if (use_incomplete_prec_)
        {
            if (verbosity_ > 3)
            {
                timer_->Start_Timer();
            }
            HDSA::Ptr<HDSA::Incomplete_Chol_Factor<RealT>> L = E_u_->Get_Incomplete_Chol_Factor();
            E_u_solver_->Set_Incomplete_Factor(L);
            if (verbosity_ > 3)
            {
                RealT elaped_time = timer_->End_Timer();
                out_stream_ << "E_u incomplete factorization took " << elaped_time << " seconds." << std::endl;
            }
            Assemble_W_u_Acute();
        }
    }

    void Apply_E_u_Inverse(HDSA::Vector<RealT> &u_out, const HDSA::Vector<RealT> &u_in) const
    {
        if (verbosity_ > 3)
        {
            timer_->Start_Timer();
        }
        std::string output_message = E_u_solver_->Apply_A_Inverse(u_out, u_in);
        if (verbosity_ > 3)
        {
            RealT elapsed_time = timer_->End_Timer();
            out_stream_ << output_message << " in " << elapsed_time << " seconds." << std::endl;
        }
    }

    void Assemble_W_u_Acute(void)
    {
        int max_entries_per_row = 3 * E_u_->Get_Max_Nonzeros_Per_Row(); // This may fail in spatial dimensions > 2. Need
                                                                        // to test this and possibly modify.

        HDSA::Ptr<HDSA::Sparse_Matrix<RealT>> D_sm = E_u_->Clone(1);
        D_sm->Set_Diagonal(*M_lumped_, true);
        HDSA::Ptr<HDSA::Sparse_Matrix<RealT>> tmp = E_u_->Clone(max_entries_per_row);
        W_u_acute_ = E_u_->Clone(max_entries_per_row);

        E_u_->Matrix_Matrix_Multiply(*tmp, *D_sm, true, false);
        tmp->Matrix_Matrix_Multiply(*W_u_acute_, *E_u_, false, false);
    }

    const HDSA::Ptr<HDSA::Sparse_Matrix<RealT>> Get_S(void) const
    {
        return S_;
    }

    const HDSA::Ptr<HDSA::Sparse_Matrix<RealT>> Get_M(void) const
    {
        return M_;
    }

    template <class ScalarType> class Shifted_Bilaplacian_Operator : public HDSA::Linear_Operator<ScalarType>
    {
      private:
        const HDSA::MD_Bilaplacian_u_Prior_Interface<ScalarType> *bilapliacian_u_prior_interface_;
        const ScalarType scalar_;

      public:
        Shifted_Bilaplacian_Operator(const HDSA::MD_Bilaplacian_u_Prior_Interface<ScalarType> *bilapliacian_u_prior_interface, const ScalarType scalar)
            : bilapliacian_u_prior_interface_(bilapliacian_u_prior_interface), scalar_(scalar)
        {
        }

        ~Shifted_Bilaplacian_Operator()
        {
        }

        void Apply(HDSA::Vector<ScalarType> &y, const HDSA::Vector<ScalarType> &x) const
        {
            HDSA::Ptr<HDSA::Vector<RealT>> tmp1 = x.Clone();
            bilapliacian_u_prior_interface_->E_u_->Apply(*tmp1, x);
            HDSA::Ptr<HDSA::Vector<RealT>> tmp2 = x.Clone();
            bilapliacian_u_prior_interface_->M_u_solver_->Apply_A_Inverse(*tmp2, *tmp1);
            bilapliacian_u_prior_interface_->E_u_->Apply(y, *tmp2);

            tmp1->Zeros();
            bilapliacian_u_prior_interface_->M_->Apply(*tmp1, x);
            y.Scaled_Plus(scalar_, *tmp1);
        }
    };
};
} // namespace HDSA

#include "HDSA_MD_Determine_u_Hyperparameters_Def.hpp"

#endif
