class Solution {
public:
    string getHint(string secret, string guess) {
        int bulls = 0, cows = 0;
        int diff[10] = {};
        for (int i = 0; i < secret.size(); i++) {
            int a = secret[i] - '0', b = guess[i] - '0';
            if (a == b) {
                bulls++;
                continue;
            }
            if (diff[a]++ < 0) cows++;
            if (diff[b]-- > 0) cows++;
        }
        return to_string(bulls) + "A" + to_string(cows) + "B";
    }
};
