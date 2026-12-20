class Solution {
    public int distributeCandies(int[] candyType) {
        Set<Integer> seen = new HashSet<>();
        int limit = candyType.length / 2;
        for (int x : candyType) {
            seen.add(x);
            if (seen.size() == limit) return limit;
        }
        return seen.size();
    }
}
