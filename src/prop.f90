
program propagator

implicit none

integer, parameter :: dp = kind(1.0d0)

! --- physical constants ---
real(dp), parameter :: au_time_fs = 0.02418884326505    ! 1 a.u. time  in fs
real(dp), parameter :: I0_Wpcm2   = 3.50944506e16

real(dp), allocatable :: D(:,:)
real(dp), allocatable, target :: E(:,:)
real(dp), pointer :: E1(:)

complex(dp), allocatable :: C(:)

integer :: N

! --- parametrization ---
real(dp) :: I_Wpcm2, omega, T_au, dt, t0, tf 
namelist /input_params/ I_Wpcm2, omega, T_au, dt, t0, tf

logical :: exists

real(dp) :: wt1, tmeas, elapsed
character(len=128) :: eigen_file, dipole_file

real(dp) :: rpar(6)
integer :: ipar(2)


I_Wpcm2 = 1.0e12_dp           ! intensity
omega   = 1.5_dp              ! freq. (a.u.)
T_au    = 2.0_dp/au_time_fs   ! 3 fs
dt      = 0.1_dp              ! time step
t0      = -3.0_dp * T_au      ! start time
tf      =  3.0_dp * T_au      ! stop time

eigen_file = 'eigenvalues_2000_2_5.bin'
dipole_file = 'integraldipole_2000_2_5.bin'

! Try to read namelist file if it exists
inquire(file="input.nml", exist=exists)

if (exists) then
    print *, "reading input from namelist"
    read: block
        integer :: unit
        open(newunit=unit, file="input.nml", status="old", action="read")
        read(unit, nml=input_params)
        close(unit)
        
        T_au = T_au/au_time_fs
        t0 = t0 * T_au
        tf = tf * T_au
    end block read
end if

print *, "params: ", I_Wpcm2, omega, t_au, dt, t0, tf

!---

wt1 = get_wtime()

call read_energies_bin(eigen_file, E, LMAX=1, N=N)
E1(1:N) => E(1:N,1)
call read_dipoles_bin(dipole_file, D)
elapsed = get_wtime() - wt1

write(*,'("1. initialization took ",F12.4," min")') elapsed/60.0_dp 

!---

    allocate(C(N))

    rpar = [I_Wpcm2, omega, T_au, dt, t0, tf]
    ipar = [100, huge(0)]

    tmeas = get_wtime()
    call run_propagation(N,E,D,C,rpar,ipar)
    elapsed = (get_wtime() - tmeas)/60.0_dp

    write(*,'("2. execution took ",F12.4," min")') elapsed

!---

    ! tmeas = get_wtime()
    ! call write_spectrum(E,C,dE=0.0025_dp)
    ! elapsed = (get_wtime() - tmeas)/60.0_dp

    ! write(*,'("3. post-processing took ",F12.4," min")') elapsed

!---

    elapsed = (get_wtime() - wt1)/60.0_dp 
    write(*,'("4. done! total time elapsed is ",F12.4," min")') elapsed

contains

    impure real(dp) function get_wtime()

        integer(8), save :: tic, rate
        logical, save :: init = .false.

        integer(8) :: toc

        if (.not. init) then
            call system_clock(count=tic,count_rate=rate)
            init = .true.
        end if

        call system_clock(toc)
        get_wtime = real(toc - tic,kind=dp) / real(rate,kind=dp)
        tic = toc

    end function


subroutine read_energies_bin(filename,E,lmax,n)
   character(len=*), intent(in) :: filename
   real(dp), intent(out), allocatable :: E(:,:)
   integer, intent(in), optional :: lmax
   integer, intent(out), optional :: n

   integer :: unit
   integer(8) :: n_, lmax_

   open(newunit=unit, &
        access='stream', &
        action='read', &
        status='old', &
        file=trim(filename))

   read(unit) n_, lmax_

   print *, n_, lmax_

   if (present(lmax)) then
      lmax_ = min(int(lmax,8),lmax_)
      if (lmax_ < 1) error stop "invalid value for lmax"
   end if

   allocate(E(n_,lmax_))
   read(unit) E

   if (present(n)) n = int(n_)

end subroutine

subroutine read_dipoles_bin(filename,D,n)
   use, intrinsic :: iso_fortran_env, only: error_unit
   character(len=*), intent(in) :: filename
   real(dp), intent(out), allocatable :: D(:,:)
   integer, intent(out), optional :: n 

   integer(8) :: dims(2), n_
   integer :: unit

   open(newunit=unit, &
        access='stream', &
        action='read', &
        status='old', &
        file=trim(filename))

   read(unit) dims

   if (dims(1) /= dims(2)) then
      write(error_unit,'(A)') "warning: expected square array"
   end if

   n_ = dims(1)

   allocate(D(n_,n_))

   read(unit) D

   if (present(n)) n = int(n_)

end subroutine


! --- full propagation loop ---

subroutine run_propagation(n,E,D,C,rpar,ipar)

    use, intrinsic :: iso_fortran_env, only: error_unit

    integer, intent(in) :: n
    real(dp), intent(in) :: E(n), D(n,n)
    complex(dp), intent(out) :: C(n)
    real(dp), intent(in) :: rpar(6)
    integer, intent(in) :: ipar(2)

    complex(dp), allocatable :: Ccurr(:), Cnext(:)

    real(dp), parameter :: zero = 0.0_dp
    real(dp), parameter :: ctol = 1.0e-6_dp

    integer :: step, out_step, max_step
    real(dp) :: nrm, t

    real(dp) :: I_Wpcm2, omega, T_au, dt, t_start, t_final

    I_Wpcm2 = rpar(1)
    omega   = rpar(2)
    T_au    = rpar(3)
    dt      = rpar(4)
    t_start = rpar(5)
    t_final = rpar(6)

    out_step = ipar(1)
    max_step = ipar(2)

    if (max_step < 1) max_step = huge(max_step)

    allocate(Ccurr(N),Cnext(N))

    ! Initial condition
    Ccurr(:) = cmplx(zero,zero,kind=dp)
    Ccurr(1) = 1.0_dp

    Cnext = Ccurr

    print *, allocated(Cnext), allocated(Ccurr)

    step = 0
    t = t_start

    nrm = 1.0_dp

    do while (t < t_final .and. step < max_step)

         if (mod(step,out_step) == 0) then
             print *, "t = ", t*au_time_fs, " fs   |C|² = ", abs(dot_product(Ccurr,Ccurr))
         end if

         !Cnext = propagate_step(E, D, Ccurr, t, dt, I_Wpcm2, T_au, omega)

    !     !nrm = real(sum(Cnext%re**2 + Cnext%im**2),dp)
        nrm = dot_product(Cnext,Cnext)

        if (abs(nrm - 1.0_dp) > ctol) then
            write(error_unit, &
                '("Warning: |C| drift = ",G12.0," at t = ",G12.0)') nrm, t
        end if

        swap: block
            complex(dp), allocatable :: Ctmp(:)
            call move_alloc(from=Cnext,to=Ctmp)
            call move_alloc(from=Ccurr,to=Cnext)
            call move_alloc(from=Ctmp,to=Ccurr)
        end block swap

        t = t + dt
        step = step + 1
    end do

    C = Ccurr

end subroutine


! --- pulse shape ---
pure real(dp) function laser_pulse(t,I_Wpcm2,T_au,omega)
    real(dp), intent(in) :: t, I_Wpcm2, T_au, omega

    real(dp) :: F0, A0, x

    F0 = sqrt(I_Wpcm2/I0_Wpcm2)
    A0 = F0/omega
    x = t/T_au

    laser_pulse = A0*exp(-x*x)*cos(omega*t)
end function


! --- single Taylor step ---
function propagate_step(E,D,C,t,dt,I_Wpcm2,bigT,omega,tol,max_order) result(Cnext)
    real(dp), intent(in) :: E(n), D(n,n)
    complex(dp), intent(in) :: C(n)
    real(dp), intent(in) :: t, dt, I_Wpcm2, bigT, omega
    real(dp), intent(in) :: tol, max_order

    complex(dp), allocatable :: Cnext(:), term(:)

    complex(dp) :: HtC(n), HtC_t(n), minus_i_dt
    real(dp) :: nrm, cnrm
    integer :: j, k

    allocate(Cnext,source=C)

    minus_i_dt = cmplx(0.0_dp, -dt, kind=dp)

    !do j = 1, N
    !    do k = 1, N
    !        D(j,k) = (E(j) - E(k))*D(j,k)
    !    end do
    !end do


    call H_times_C_F90(E,D,C,HtC,t,I_Wpcm2,bigT,omega)

    allocate(term(N))
    term = cmplx(0.0_dp,0.0_dp,dp)

    term = minus_i_dt * HtC

    k = 1

    nrm = dot_product(term,term)
    cnrm = dot_product(Cnext,Cnext)

    do while ( nrm > tol * cnrm .and. k < max_order)

        Cnext = Cnext + term

        call H_times_C_F90(E,D,term,HtC_t, t, I_Wpcm2, bigT, omega)

        term = (minus_i_dt/real(k+1,dp)) * HtC_t

        k = k + 1
    end do

    Cnext = Cnext + term

    print *, "Taylor expansion terminated at order k = ", k


end function

end program