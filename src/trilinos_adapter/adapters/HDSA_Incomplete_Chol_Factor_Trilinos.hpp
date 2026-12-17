/***********************************************************************
 HdsaLib - A library for Hyper-differential Sensitivity Analysis

 Questions? Contact Joseph Hart (joshart@sandia.gov)
************************************************************************/

#ifndef HDSA_INCOMPLETE_CHOL_FACTOR_TRILINOS_HPP
#define HDSA_INCOMPLETE_CHOL_FACTOR_TRILINOS_HPP

#include "HDSA_Tpetra_Vector.hpp"
#include "Ifpack2_RILUK_decl.hpp"
#include "Tpetra_CrsMatrix_decl.hpp"
#include "Teuchos_CommHelpers.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

namespace HDSA {

template <class RealT> class Incomplete_Chol_Factor_Trilinos : public HDSA::Incomplete_Chol_Factor<RealT> {

private:
  const HDSA::Ptr<Tpetra::CrsMatrix<RealT>> A_;
  HDSA::Ptr<Ifpack2::RILUK<Tpetra::RowMatrix<>>> riluk_prec;
  HDSA::Ptr<const Tpetra::CrsMatrix<RealT>> L_;
  HDSA::Ptr<Ifpack2::LocalSparseTriangularSolver<Tpetra::RowMatrix<>>> L_solver_;
  HDSA::Ptr<const Tpetra::CrsMatrix<RealT>> U_;
  HDSA::Ptr<Ifpack2::LocalSparseTriangularSolver<Tpetra::RowMatrix<>>> U_solver_;
  HDSA::Ptr<const Tpetra::Vector<RealT>> D_;

public:
  Incomplete_Chol_Factor_Trilinos(const HDSA::Ptr<Tpetra::CrsMatrix<RealT>>& A) : A_(A) {
    riluk_prec =
        HDSA::makePtr<Ifpack2::RILUK<Tpetra::RowMatrix<>>>(HDSA::dynamicPtrCast<const Tpetra::RowMatrix<>>(A_));
    riluk_prec->initialize();
    riluk_prec->compute();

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

    D_ = HDSA::makePtrFromRef(riluk_prec->getD());

    // Diagnostic: report the range of the factorization pivots D 
    {
      Teuchos::ArrayRCP<const RealT> D_data = D_->getData();
      const size_t n_local = D_->getLocalLength();
      RealT local_min = std::numeric_limits<RealT>::max();
      RealT local_max = std::numeric_limits<RealT>::lowest();
      long local_nonpositive = 0;
      long local_nonfinite = 0;
      for (size_t i = 0; i < n_local; i++) {
        const RealT d = D_data[i];
        if (!std::isfinite(d)) {
          local_nonfinite++;
          continue;
        }
        local_min = std::min(local_min, d);
        local_max = std::max(local_max, d);
        if (d <= 0.0) { local_nonpositive++; }
      }

      Teuchos::RCP<const Teuchos::Comm<int>> comm = A_->getComm();
      RealT global_min, global_max;
      long global_nonpositive, global_nonfinite;
      long local_n = static_cast<long>(n_local), global_n;
      Teuchos::reduceAll<int, RealT>(*comm, Teuchos::REDUCE_MIN, local_min, Teuchos::outArg(global_min));
      Teuchos::reduceAll<int, RealT>(*comm, Teuchos::REDUCE_MAX, local_max, Teuchos::outArg(global_max));
      Teuchos::reduceAll<int, long>(*comm, Teuchos::REDUCE_SUM, local_nonpositive, Teuchos::outArg(global_nonpositive));
      Teuchos::reduceAll<int, long>(*comm, Teuchos::REDUCE_SUM, local_nonfinite, Teuchos::outArg(global_nonfinite));
      Teuchos::reduceAll<int, long>(*comm, Teuchos::REDUCE_SUM, local_n, Teuchos::outArg(global_n));

      HDSA_TEST_FOR_EXCEPTION(global_nonpositive > 0 || global_nonfinite > 0, std::logic_error,
                              "Error in HDSA::Incomplete_Chol_Factor_Trilinos: the incomplete factorization produced "
                                  << global_nonpositive << " nonpositive and " << global_nonfinite
                                  << " non-finite diagonal (pivot) entries out of " << global_n
                                  << ". The incomplete Cholesky preconditioner is not usable for this matrix."
                                  << std::endl);
    }
  }

  virtual ~Incomplete_Chol_Factor_Trilinos() {}

  void Apply(HDSA::Vector<RealT>& vec_out, const HDSA::Vector<RealT>& vec_in) const {
    HDSA::Tpetra_Vector<RealT>& evec_out = dynamic_cast<HDSA::Tpetra_Vector<RealT>&>(vec_out);

    HDSA::Ptr<HDSA::Vector<RealT>> vec = vec_in.Clone();
    HDSA::Tpetra_Vector<RealT>& evec = dynamic_cast<HDSA::Tpetra_Vector<RealT>&>(*vec);

    // Scaling by square root of the diagonal
    vec->Set(vec_in);
    Teuchos::ArrayRCP<const RealT> vec_data = evec.getVector()->getData(0);
    Teuchos::ArrayRCP<const RealT> D_data = D_->getData();
    for (int i = 0; i < evec.getVector()->getLocalLength(); i++) {
      evec.getVector()->replaceLocalValue(i, 0, vec_data[i] / std::sqrt(D_data[i]));
    }

    // Applying L factor
    L_->apply(*evec.getVector(), *evec_out.getVector());
    // Picking up the diagonal contribution since L does not store the diagonal of ones
    vec_out.Plus(*vec);
  }

  void Apply_Inverse(HDSA::Vector<RealT>& vec_out, const HDSA::Vector<RealT>& vec_in) const {
    HDSA::Tpetra_Vector<RealT>& evec_out = dynamic_cast<HDSA::Tpetra_Vector<RealT>&>(vec_out);
    const HDSA::Tpetra_Vector<RealT>& evec_in = dynamic_cast<const HDSA::Tpetra_Vector<RealT>&>(vec_in);
    // Solving triangular system
    L_solver_->apply(*evec_in.getVector(), *evec_out.getVector());

    // Scaling by square root of the diagonal
    Teuchos::ArrayRCP<const RealT> vec_out_data = evec_out.getVector()->getData(0);
    Teuchos::ArrayRCP<const RealT> D_data = D_->getData();
    for (int i = 0; i < evec_out.getVector()->getLocalLength(); i++) {
      evec_out.getVector()->replaceLocalValue(i, 0, vec_out_data[i] * std::sqrt(D_data[i]));
    }
  }

  void Apply_Inverse_Transpose(HDSA::Vector<RealT>& vec_out, const HDSA::Vector<RealT>& vec_in) const {

    HDSA::Ptr<HDSA::Vector<RealT>> vec = vec_in.Clone();
    HDSA::Tpetra_Vector<RealT>& evec = dynamic_cast<HDSA::Tpetra_Vector<RealT>&>(*vec);

    // Scaling by square root of the diagonal
    vec->Set(vec_in);
    Teuchos::ArrayRCP<const RealT> vec_data = evec.getVector()->getData(0);
    Teuchos::ArrayRCP<const RealT> D_data = D_->getData();
    for (int i = 0; i < evec.getVector()->getLocalLength(); i++) {
      evec.getVector()->replaceLocalValue(i, 0, vec_data[i] * std::sqrt(D_data[i]));
    }

    // Solving triangular system
    HDSA::Tpetra_Vector<RealT>& evec_out = dynamic_cast<HDSA::Tpetra_Vector<RealT>&>(vec_out);
    U_solver_->apply(*evec.getVector(), *evec_out.getVector());
  }
};
} // namespace HDSA
#endif
