class HitCounter {
    int stamp[300] = {}, freq[300] = {};

public:
    void hit(int timestamp) {
        int i = timestamp % 300;
        if (stamp[i] != timestamp) {
            stamp[i] = timestamp;
            freq[i] = 0;
        }
        freq[i]++;
    }
    int getHits(int timestamp) {
        int ans = 0;
        for (int i = 0; i < 300; i++)
            if (timestamp - stamp[i] < 300) ans += freq[i];
        return ans;
    }
};
