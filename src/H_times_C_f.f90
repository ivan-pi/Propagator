

! xy = (a + ib)(c + id) =
!    = (ac - bd) + i (ad + bc)
!
! for a = 0
!    = -bd + i (bc)
!


subroutine H_times_C_F90(N, E, D, alpha, C, result) bind(c,name="H_times_C_F90")

    use, intrinsic :: iso_c_binding, only: c_double, c_int, &
        c_double_complex

    !$ use omp_lib

    implicit none
    integer(c_int), intent(in), value :: N
    real(c_double), intent(in), value :: alpha

    real(c_double), intent(in) :: E(N), D(N,N)
    complex(c_double_complex), intent(in) :: C(N)

    complex(c_double_complex), intent(inout) :: result(N)

    real(c_double), parameter :: zero = 0

    integer :: j, k
    !real(c_double) :: Ajk
    complex(c_double_complex) :: Vjk

    integer :: tid, nthr, chunk, lo, hi

    tid = 0
    nthr = 1

    ! Main loop
    !$omp parallel default(private) shared(D,E,alpha,result,C,N)
    !$ tid = omp_get_thread_num()
    !$ nthr = omp_get_num_threads()
    chunk = (N + nthr - 1) / nthr
    lo = tid*chunk + 1
    hi = min((tid+1)*chunk,N)

    ! Zero out result
    result(lo:hi) = 0

    do k = 1, N
        !$omp simd private(Vjk)
        do j = lo, hi
            !if(D(j,k) == zero) cycle
            !Vjk = cmplx(zero, (E(j) - E(k))*D(j,k)*alpha,kind=c_double_complex)
        
!            Vjk = cmplx(zero, D(j,k)*alpha,kind=c_double_complex)
!            result(j) = result(j) + Vjk * C(k)

            result(j) = result(j) + cmplx( &
                -D(j,k)*alpha*C(k)%im, &
                 D(j,k)*alpha*C(k)%re, kind=c_double_complex)


        end do
    end do

    ! Diagonal correction: result(j) += C(j) * E(j)
    !$omp simd
    do j = lo, hi
        result(j) = result(j) + C(j) * E(j)
    end do

    !$omp end parallel

end subroutine


subroutine H_times_C_LRZ(N, E, D, alpha, C, result) bind(C,name="H_times_C_LRZ")

    use, intrinsic :: iso_c_binding, only: c_double, c_int, &
        c_double_complex

    !$ use omp_lib

    implicit none
    integer(c_int), intent(in), value :: N
    real(c_double), intent(in), value :: alpha

    real(c_double), intent(in) :: E(N), D(N,N)
    complex(c_double_complex), intent(in) :: C(N)

    complex(c_double_complex), intent(inout) :: result(N)

    real(c_double), parameter :: zero = 0

    integer :: j, k
    real(c_double) :: Ajk
    complex(c_double_complex) :: Vjk

    integer :: tid, nthr, chunk, lo, hi

    tid = 0
    nthr = 1

    ! Main loop
    !$omp parallel default(private) shared(D,E,alpha,result,C,N)
    !$ tid = omp_get_thread_num()
    !$ nthr = omp_get_num_threads()
    chunk = (N + nthr - 1) / nthr
    lo = tid*chunk + 1
    hi = min((tid+1)*chunk,N)

    ! Zero out result
    result(lo:hi) = C(lo:hi) * E(lo:hi)

    do k = 1, N
        do j = lo, hi
            Vjk = cmplx(zero, (E(j) - E(k))*D(j,k)*alpha,kind=c_double_complex)
            result(j) = result(j) + Vjk * C(k)
        end do
    end do

    !$omp end parallel



end subroutine

