      program denmerge
      integer grid,gridx,gridy,gridz,iseed
c      parameter (grid=2048,ishrink=2,ng=grid/ishrink)
      parameter (grid=2048,ishrink=4,ng=grid/ishrink)
      real rho(grid,grid)
      real*8 rhos(ng,ng,ng)

      open(3,file='dmdens_cic_130.dat',status='old',form='unformatted')
      read(3) gridx,gridy,gridz
      write(*,*) gridx,gridy,gridz
c           
      do ii=1,ng
         do jj=1,ng
            do kk=1,ng
               rhos(ii,jj,kk)=0.
            enddo
         enddo
      enddo      
c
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
               rhos((ii-1)/ishrink+1,(jj-1)/ishrink+1,(kk-1)/ishrink+1)=
     &   rhos((ii-1)/ishrink+1,(jj-1)/ishrink+1,(kk-1)/ishrink+1)+
     &   rho(ii,jj)
            enddo
         enddo
      enddo
      write(*,*) 'dmax = ',dmax
      write(*,*) 'at ',iidmax,jjdmax,kkdmax
c      write(*,*) 'dmin = ',dmin
      write(*,*) 'density zero ',izero
      close(3)
      open(4,file='den512_z4.dat',form='unformatted')
      write(4) rhos
      end
