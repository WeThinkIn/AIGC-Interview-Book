class Solution {
public:
    int minMutation(string startGene, string endGene, vector<string>& bank) {
        if (startGene == endGene) return 0;
        queue<string> q;
        q.push(startGene);
        vector<char> seen(bank.size());
        for (int d = 1; !q.empty(); d++) {
            int count = q.size();
            while (count--) {
                string s = q.front();
                q.pop();
                for (int i = 0; i < bank.size(); i++) {
                    if (seen[i]) continue;
                    int diff = 0;
                    for (int j = 0; j < s.size() && diff <= 1; j++)
                        diff += s[j] != bank[i][j];
                    if (diff != 1) continue;
                    if (bank[i] == endGene) return d;
                    seen[i] = 1;
                    q.push(bank[i]);
                }
            }
        }
        return -1;
    }
};
