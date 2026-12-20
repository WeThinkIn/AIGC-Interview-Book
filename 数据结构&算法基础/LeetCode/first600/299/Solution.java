class Solution {
    public String getHint(String secret, String guess) {
        int bulls = 0, cows = 0;
        int[] diff = new int[10];
        for (int i = 0; i < secret.length(); i++) {
            int a = secret.charAt(i) - '0', b = guess.charAt(i) - '0';
            if (a == b) {
                bulls++;
                continue;
            }
            if (diff[a]++ < 0) cows++;
            if (diff[b]-- > 0) cows++;
        }
        return bulls + "A" + cows + "B";
    }
}
