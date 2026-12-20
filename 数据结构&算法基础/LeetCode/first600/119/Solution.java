class Solution {
    public List<Integer> getRow(int rowIndex) {
        Integer[] row = new Integer[rowIndex + 1];
        long x = 1;
        for (int i = 0; i <= rowIndex / 2; i++) {
            if (i > 0)
                x = x * (rowIndex - i + 1) / i;
            row[i] = row[rowIndex - i] = (int) x;
        }
        return Arrays.asList(row);
    }
}
