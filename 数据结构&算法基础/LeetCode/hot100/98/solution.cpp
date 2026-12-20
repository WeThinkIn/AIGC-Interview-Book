class Solution {
public:
    bool isValidBST(TreeNode* root) {
        vector<TreeNode*> path;
        long long prev = LLONG_MIN;
        while (root || !path.empty()) {
            while (root) {
                path.push_back(root);
                root = root->left;
            }
            root = path.back();
            path.pop_back();
            if (root->val <= prev) return false;
            prev = root->val;
            root = root->right;
        }
        return true;
    }
};
