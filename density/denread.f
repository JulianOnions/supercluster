      program denread
      integer grid,gridx,gridy,gridz,iseed
      parameter (grid=2048)
      real rho(grid,grid)

      open(3,file='dmdens_cic_130.dat',status='old',form='unformatted')
      read(3) gridx,gridy,gridz
      write(*,*) gridx,gridy,gridz
      dmax=0
      iidmax=0
      jjdmax=0
      kkdmax=0
      dmin=1e10
      izero=0
      do kk=1,grid
         write(*,*) kk
         read(3) ((rho(ii,jj),ii=1,grid),jj=1,grid)
         do ii=1,grid
            do jj=1,grid
               dmax=max(rho(ii,jj),dmax)
c               if (rho(ii,jj).gt.7e-11) dmin=min(rho(ii,jj),dmin)
               if (dmax.eq.rho(ii,jj)) then
               iidmax=ii
               jjdmax=jj
               kkdmax=kk
               endif
               if (rho(ii,jj).eq.0.) then
c               write(*,*) 'dens zero ',ii,jj,kk
                  izero=izero+1
               endif
            enddo
         enddo
      enddo
      write(*,*) 'dmax = ',dmax
      write(*,*) 'at ',iidmax,jjdmax,kkdmax
c      write(*,*) 'dmin = ',dmin
      write(*,*) 'density zero ',izero,grid*grid*3
      close(3)
      end
