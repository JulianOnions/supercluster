#! /usr/bin/awk -f

BEGIN { 
        i = 0
        while(getline line < "nearest_peaks_512.txt") {
                gsub(/\(\s*/, "", line); gsub(/\s*\)/, "", line); gsub(/,/, " ", line)
                $0 = line
                if ($1 ~ /^#/) continue
                if ($1 ~ /^=/) break
                if ($3 < 1) continue
                x[i] = $8; y[i] = $9; z[i] = $10; bestdist[i] = 1e10; odist[i] = $3
                origx[i] = $5; origy[i] = $6; origz[i] = $7
                # print substr($5, 2), $6, substr($7, -2), $3
                # printf "# Center %d at (%f, %f, %f) with original distance %.2f\n", i, x[i], y[i], z[i], odist[i]
                i++
        }
        MAXN = i
}

/^#/ { next; }
{
        nx = $2; ny = $3; nz = $4
        for (i = 0; i < MAXN; i++) {
                dx = nx - x[i]; dy = ny - y[i]; dz = nz - z[i]
                dist = sqrt(dx*dx + dy*dy + dz*dz)
                if (dist < bestdist[i]) {
                        bestdist[i] = dist
                        bx[i] = nx; by[i] = ny; bz[i] = nz
                        # printf "Nearest peak: to (%f, %f, %f) is at (%f, %f, %f)  at distance %.2f\n", x[i], y[i], z[i], nx, ny, nz, dist
                }
        }
}

END {
        for (i = 0; i < MAXN; i++) {
                printf "Best distance to center (%f, %f, %f) is %.2f was %.2f at (%f, %f, %f)\n", x[i], y[i], z[i], bestdist[i], odist[i], bx[i], by[i], bz[i]
        }
}