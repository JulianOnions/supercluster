#! /usr/bin/awk -f 

# Filter the catalog

BEGIN {
        OFS = ","
        MINMASS = 2.754229e+13 # e13.44
        print "dbid,rockstarid,scale,desc_scale,descid,nprog,pid,upid,desc_pid,phantom,mvir_sam,mvir,rvir,rs,vrms,mmp,lastmm_scale,vmax,x,y,z,vx,vy,vz,angmom_x,angmom_y,angmom_z,spin,breadthfirstid,depthfirstid,treerootid,forestid,orighaloid,rockstar_snapnum,snapnum,nextcoprog_depthfirstid,mainleaf_depthfirstid,lastprog_depthfirstid,rs_klypin,mvir_all,m200b,m200c,m500c,m2500c,xoff,voff,spin_bullock,axisratio_2_1,axisratio_3_1,axis1_x,axis1_y,axis1_z,axisratio_2_1_500c,axisratio_3_1_500c,axis1_x_500c,axis1_y_500c,axis1_z_500c,t_u,m_pe_behroozi,m_pe_diemer,macc,mpeak,vacc,vpeak,halfmass_scale,accrate_inst,accrate_100myr,accrate_1tdyn,accrate_2tdyn,accrate_mpeak,mpeak_scale,acc_scale,first_acc_scale,first_acc_mvir,first_acc_vmax,vmax_mpeak,ix,iy,iz,phkey"
}
/^#/ { next; }

$41 > MINMASS { 
        id = $2
        $2 = $1
        $1 = id
        print "125" $1,$0 
}
