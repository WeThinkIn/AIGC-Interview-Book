class Solution {
public:
    vector<int> findMode(TreeNode* root) {
        vector<int> out;
        int prev = 0, run = 0, best = 0;
        while (root) {
            if (root->left) {
                auto p = root->left;
                while (p->right && p->right != root)
                    p = p->right;
                if (!p->right) {
                    p->right = root;
                    root = root->left;
                    continue;
                }
                p->right = nullptr;
            }
            run = root->val == prev ? run + 1 : 1;
            prev = root->val;
            if (run > best) {
                best = run;
                out.clear();
            }
            if (run == best) out.push_back(prev);
            root = root->right;
        }
        return out;
    }
};
