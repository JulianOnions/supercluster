#! /usr/bin/awk -f

BEGIN {
        OFS =","

}

NR == 1 {
    # Process the first line (header)
    # print "Processing header: " $0
    $1 = substr($1, 2)
    print   
    next
}
/^#/ {
    # Skip comment lines
    next
}

{
    $1 = $1
    print 
}