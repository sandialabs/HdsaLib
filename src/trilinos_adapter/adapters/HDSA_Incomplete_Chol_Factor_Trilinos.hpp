/***********************************************************************
 HdsaLib - A library for Hyper-differential Sensitivity Analysis

 Questions? Contact Joseph Hart (joshart@sandia.gov)
************************************************************************/

#ifndef HDSA_INCOMPLETE_CHOL_FACTOR_TRILINOS_HPP
#define HDSA_INCOMPLETE_CHOL_FACTOR_TRILINOS_HPP

#include "HDSA_Tpetra_Vector.hpp"
#include "Ifpack2_RILUK_decl.hpp"
#include "Teuchos_CommHelpers.hpp"
#include "Teuchos_ParameterList.hpp"
#include "Tpetra_CrsMatrix_decl.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

namespace HDSA
{

template <class RealT> class Incomplete_Chol_Factor_Trilinos : public HDSA::Incomplete_Chol_Factor<RealT>
{

  private:
    const HDSA::Ptr<Tpetra::CrsMatrix<RealT>> A_;
    HDSA::Ptr<Ifpack2::RILUK<Tpetra::RowMatrix<>>> riluk_prec;
    HDSA::Ptr<const Tpetra::CrsMatrix<RealT>> L_;
    HDSA::Ptr<Ifpack2::LocalSparseTriangularSolver<Tpetra::RowMatrix<>>> L_solver_;
    HDSA::Ptr<const Tpetra::CrsMatrix<RealT>> U_;
    HDSA::Ptr<Ifpack2::LocalSparseTriangularSolver<Tpetra::RowMatrix<>>> U_solver_;
    HDSA::Ptr<const Tpetra::Vector<RealT>> D_;
    static constexpr RealT threshold_increment_ = 0.02;
    static constexpr int max_threshold_retries_ = 50;

    // Globally reduced statistics of the stored (reciprocal) pivots D_
    struct Pivot_Statistics
    {
        long size = 0;
        long num_nonpositive = 0;
        long num_nonfinite = 0;
        RealT min = 0.0; // over finite entries
        RealT max = 0.0; // over finite entries
    };

    Pivot_Statistics Compute_Pivot_Statistics(void) const
    {
        Teuchos::ArrayRCP<const RealT> D_data = D_->getData();
        const size_t n_local = D_->getLocalLength();
        RealT local_min = std::numeric_limits<RealT>::max();
        RealT local_max = std::numeric_limits<RealT>::lowest();
        long local_nonpositive = 0;
        long local_nonfinite = 0;
        for (size_t i = 0; i < n_local; i++)
        {
            const RealT d = D_data[i];
            if (!std::isfinite(d))
            {
                local_nonfinite++;
                continue;
            }
            local_min = std::min(local_min, d);
            local_max = std::max(local_max, d);
            if (d <= 0.0)
            {
                local_nonpositive++;
            }
        }

        Teuchos::RCP<const Teuchos::Comm<int>> comm = A_->getComm();
        Pivot_Statistics stats;
        long local_n = static_cast<long>(n_local);
        Teuchos::reduceAll<int, RealT>(*comm, Teuchos::REDUCE_MIN, local_min, Teuchos::outArg(stats.min));
        Teuchos::reduceAll<int, RealT>(*comm, Teuchos::REDUCE_MAX, local_max, Teuchos::outArg(stats.max));
        Teuchos::reduceAll<int, long>(*comm, Teuchos::REDUCE_SUM, local_nonpositive, Teuchos::outArg(stats.num_nonpositive));
        Teuchos::reduceAll<int, long>(*comm, Teuchos::REDUCE_SUM, local_nonfinite, Teuchos::outArg(stats.num_nonfinite));
        Teuchos::reduceAll<int, long>(*comm, Teuchos::REDUCE_SUM, local_n, Teuchos::outArg(stats.size));
        return stats;
    }

  public:
    Incomplete_Chol_Factor_Trilinos(const HDSA::Ptr<Tpetra::CrsMatrix<RealT>> &A, int level_of_fill = 0, RealT relative_threshold = 1.0) : A_(A)
    {
        HDSA_TEST_FOR_EXCEPTION(level_of_fill < 0, std::invalid_argument, "Error in HDSA::Incomplete_Chol_Factor_Trilinos: level_of_fill must be nonnegative, got " << level_of_fill << std::endl);
        HDSA_TEST_FOR_EXCEPTION(relative_threshold < 1.0, std::invalid_argument,
                                "Error in HDSA::Incomplete_Chol_Factor_Trilinos: relative_threshold must be >= 1 so the diagonal is only strengthened, got "
                                    << relative_threshold << std::endl);

        // Factor A, and if any pivot is nonpositive or non-finite, strengthen the diagonal by increasing the relative threshold and refactor. Ifpack2 factors A + (relative_threshold - 1) * diag(A).
        const RealT initial_relative_threshold = relative_threshold;
        Pivot_Statistics stats;
        int num_retries = 0;
        while (true)
        {
            riluk_prec = HDSA::makePtr<Ifpack2::RILUK<Tpetra::RowMatrix<>>>(HDSA::dynamicPtrCast<const Tpetra::RowMatrix<>>(A_));
            Teuchos::ParameterList riluk_params;
            riluk_params.set("fact: iluk level-of-fill", level_of_fill);
            riluk_params.set("fact: relative threshold", relative_threshold);
            riluk_prec->setParameters(riluk_params);
            riluk_prec->initialize();
            riluk_prec->compute();

            D_ = HDSA::makePtrFromRef(riluk_prec->getD());
            stats = Compute_Pivot_Statistics();
            if (stats.num_nonpositive == 0 && stats.num_nonfinite == 0)
            {
                break;
            }

            HDSA_TEST_FOR_EXCEPTION(num_retries >= max_threshold_retries_, std::logic_error,
                                    "Error in HDSA::Incomplete_Chol_Factor_Trilinos: the incomplete factorization produced "
                                        << stats.num_nonpositive << " nonpositive and " << stats.num_nonfinite << " non-finite diagonal (pivot) entries out of " << stats.size
                                        << " (finite stored reciprocal pivots range from " << stats.min << " to " << stats.max << ") after " << num_retries
                                        << " retries, with the relative threshold increased from " << initial_relative_threshold << " to " << relative_threshold
                                        << ". The incomplete Cholesky preconditioner is not usable for this matrix." << std::endl);

            relative_threshold += threshold_increment_;
            num_retries++;
        }

        if (num_retries > 0 && A_->getComm()->getRank() == 0)
        {
            std::cout << "Incomplete_Chol_Factor_Trilinos: nonpositive pivots with relative threshold " << initial_relative_threshold << "; succeeded with relative threshold "
                      << relative_threshold << " after " << num_retries << " retries." << std::endl;
        }

        L_ = HDSA::makePtrFromRef(riluk_prec->getL());
        L_solver_ = HDSA::makePtr<Ifpack2::LocalSparseTriangularSolver<Tpetra::RowMatrix<>>>();
        L_solver_->setObjectLabel("lower");
        L_solver_->setMatrix(L_);
        L_solver_->initialize();
        L_solver_->compute();

        U_ = HDSA::makePtrFromRef(riluk_prec->getU());
        U_solver_ = HDSA::makePtr<Ifpack2::LocalSparseTriangularSolver<Tpetra::RowMatrix<>>>();
        U_solver_->setObjectLabel("upper");
        U_solver_->setMatrix(U_);
        U_solver_->initialize();
        U_solver_->compute();
    }

    virtual ~Incomplete_Chol_Factor_Trilinos()
    {
    }

    void Apply(HDSA::Vector<RealT> &vec_out, const HDSA::Vector<RealT> &vec_in) const
    {
        HDSA::Tpetra_Vector<RealT> &evec_out = dynamic_cast<HDSA::Tpetra_Vector<RealT> &>(vec_out);

        HDSA::Ptr<HDSA::Vector<RealT>> vec = vec_in.Clone();
        HDSA::Tpetra_Vector<RealT> &evec = dynamic_cast<HDSA::Tpetra_Vector<RealT> &>(*vec);

        // Scaling by square root of the diagonal
        vec->Set(vec_in);
        Teuchos::ArrayRCP<const RealT> vec_data = evec.getVector()->getData(0);
        Teuchos::ArrayRCP<const RealT> D_data = D_->getData();
        for (int i = 0; i < evec.getVector()->getLocalLength(); i++)
        {
            evec.getVector()->replaceLocalValue(i, 0, vec_data[i] / std::sqrt(D_data[i]));
        }

        // Applying L factor
        L_->apply(*evec.getVector(), *evec_out.getVector());
        // Picking up the diagonal contribution since L does not store the diagonal of ones
        vec_out.Plus(*vec);
    }

    void Apply_Inverse(HDSA::Vector<RealT> &vec_out, const HDSA::Vector<RealT> &vec_in) const
    {
        HDSA::Tpetra_Vector<RealT> &evec_out = dynamic_cast<HDSA::Tpetra_Vector<RealT> &>(vec_out);
        const HDSA::Tpetra_Vector<RealT> &evec_in = dynamic_cast<const HDSA::Tpetra_Vector<RealT> &>(vec_in);
        // Solving triangular system
        L_solver_->apply(*evec_in.getVector(), *evec_out.getVector());

        // Scaling by square root of the diagonal
        Teuchos::ArrayRCP<const RealT> vec_out_data = evec_out.getVector()->getData(0);
        Teuchos::ArrayRCP<const RealT> D_data = D_->getData();
        for (int i = 0; i < evec_out.getVector()->getLocalLength(); i++)
        {
            evec_out.getVector()->replaceLocalValue(i, 0, vec_out_data[i] * std::sqrt(D_data[i]));
        }
    }

    void Apply_Inverse_Transpose(HDSA::Vector<RealT> &vec_out, const HDSA::Vector<RealT> &vec_in) const
    {

        HDSA::Ptr<HDSA::Vector<RealT>> vec = vec_in.Clone();
        HDSA::Tpetra_Vector<RealT> &evec = dynamic_cast<HDSA::Tpetra_Vector<RealT> &>(*vec);

        // Scaling by square root of the diagonal
        vec->Set(vec_in);
        Teuchos::ArrayRCP<const RealT> vec_data = evec.getVector()->getData(0);
        Teuchos::ArrayRCP<const RealT> D_data = D_->getData();
        for (int i = 0; i < evec.getVector()->getLocalLength(); i++)
        {
            evec.getVector()->replaceLocalValue(i, 0, vec_data[i] * std::sqrt(D_data[i]));
        }

        // Solving triangular system
        HDSA::Tpetra_Vector<RealT> &evec_out = dynamic_cast<HDSA::Tpetra_Vector<RealT> &>(vec_out);
        U_solver_->apply(*evec.getVector(), *evec_out.getVector());
    }
};
} // namespace HDSA
#endif
