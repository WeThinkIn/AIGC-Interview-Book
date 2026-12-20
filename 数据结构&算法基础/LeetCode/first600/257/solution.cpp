class Solution {
public:
    vector<string> binaryTreePaths(TreeNode* root) {
        vector<string> out;
        string path;
        auto dfs = [&](auto&& self, TreeNode* p) -> void {
            if (!p) return;
            int len = path.size();
            if (len) path += "->";
            path += to_string(p->val);
            if (!p->left && !p->right)
                out.push_back(path);
            else {
                self(self, p->left);
                self(self, p->right);
            }
            path.resize(len);
        };
        dfs(dfs, root);
        return out;
    }
};
