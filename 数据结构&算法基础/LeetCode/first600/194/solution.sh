awk '{for(i=1;i<=NF;i++) col[i]=(NR==1 ? $i : col[i] " " $i)} END {for(i=1;i<=NF;i++) print col[i]}' file.txt
