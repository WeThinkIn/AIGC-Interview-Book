class Solution {
public:
    vector<vector<int>> verticalOrder(TreeNode* root) {
        vector<vector<int>> out;
        if (!root) return out;
        queue<pair<TreeNode*, int>> q;
        q.emplace(root, 0);
        unordered_map<int, vector<int>> cols;
        int l = 0, r = 0;
        while (!q.empty()) {
            auto [p, j] = q.front();
            q.pop();
            cols[j].push_back(p->val);
            l = min(l, j);
            r = max(r, j);
            if (p->left) q.emplace(p->left, j - 1);
            if (p->right) q.emplace(p->right, j + 1);
        }
        for (int i = l; i <= r; i++)
            out.push_back(move(cols[i]));
        return out;
    }
};
