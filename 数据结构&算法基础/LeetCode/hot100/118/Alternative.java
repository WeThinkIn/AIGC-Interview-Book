class Solution {
    public List<List<Integer>> generate(int numRows) {
        List<List<Integer>> result = new ArrayList<>(numRows);
        for (int i = 0; i < numRows; i++) {
            List<Integer> row = new ArrayList<>(i + 1);
            for (int j = 0; j <= i; j++)
                row.add(1);
            long value = 1;
            for (int j = 1; j <= i / 2; j++) {
                value = value * (i - j + 1) / j;
                row.set(j, (int) value);
                row.set(i - j, (int) value);
            }
            result.add(row);
        }
        return result;
    }
}
