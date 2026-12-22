program test_read

implicit none

integer, parameter :: dp = kind(1.0d0)

real(dp), allocatable :: eval(:,:)
integer :: n, nl, il, l, i, ii, unit, k

character(len=128) :: filename, line

!filename = "./helium/integraldipole_2000_2_5.dat"
filename = "./output.txt"

open(newunit=unit, file=filename,status='old',action="read")

N = 1258
nl = 5

allocate(eval(n,nl))

do il = 1, nl
   do i = 1, n
      ! read(unit,*) line
      ! print *, trim(line)
      ! do k = 1, len_trim(line)
      !    if (line(k:k) == achar(9)) line(k:k) = ' '
      ! end do
      ! print *, trim(line)

      read(unit,*) l, ii, eval(i,il)
   end do
end do

close(unit)

print *, "shape E ", shape(eval)
print *, "maxval E ", maxval(eval)


open(newunit=unit, &
     access='stream', &
     file="eigenvalues_2000_2_5.bin",&
     action='write',&
     status='unknown')

write(unit) shape(eval,kind=8)
write(unit) eval

close(unit)


dipole: block

real(dp), allocatable :: D(:,:), Din(:,:)
character(len=128) :: d_file

integer(8) :: t1, t2, rate

d_file = './helium/integraldipole_2000_2_5.dat'
allocate(D(n,n))

call system_clock(t1,count_rate=rate)
call read_ascii_dipoles(d_file,n,D)
call system_clock(t2)
print *, "elapsed read (.dat) = ", real(t2 - t1)/real(rate)

call write_dipoles_bin('integraldipole_2000_2_5.bin',D)

call system_clock(t1)
call read_dipoles_bin('integraldipole_2000_2_5.bin',Din)
call system_clock(t2)

print *, "elapsed read (.bin) = ", real(t2 - t1)/real(rate)

print *, "check read: ", all(D == Din)
print *, "min, max ", minval(D), maxval(D)
end block dipole

contains

subroutine write_dipoles_bin(filename,D)
   character(len=*), intent(in) :: filename
   real(dp), intent(in) :: D(:,:)

   integer :: unit

   open(newunit=unit, &
        access='stream', &
        action='write', &
        file=trim(filename))

   write(unit) shape(D,kind=8)
   write(unit) D

   close(unit)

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

   if (present(n)) n = n_

end subroutine


subroutine read_ascii_dipoles(filename,n,d)
   character(len=*), intent(in) :: filename
   integer, intent(in) :: n
   real(dp), intent(out) :: d(n,n)

   integer :: unit, i, j

   open(newunit=unit, &
        file=trim(filename), &
        action='read',&
        status='old')

   do i = 1, n
      do j = 1, n
         read(unit,*) d(i,j)
      end do
   end do

   close(unit)

end subroutine

subroutine read_energies(filename,E,lmax,n)
   character(len=*), intent(in) :: filename
   real(dp), intent(out), allocatable :: E(:,:)
   integer, intent(inout), optional :: lmax
   integer, intent(out), optional :: n

   integer :: unit
   integer(8) :: n_, lmax_

   open(newunit=unit, &
        access='stream', &
        action='read', &
        status='old', &
        file=trim(filename))

   read(unit) n_, lmax_

   if (present(lmax)) then
      lmax_ = min(lmax,lmax_)
      if (lmax_ < 1) error stop "invalid value for lmax"
   end if

   allocate(E(n_,lmax_))
   read(unit) E

   if (present(n)) n = n_

end subroutine



end program
