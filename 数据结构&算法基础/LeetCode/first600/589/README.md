# 589. N 叉树的前序遍历

简单 · 算法 · [原题](https://leetcode.cn/problems/n-ary-tree-preorder-traversal/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../588/README.md) · [下一题](../590/README.md)

按先访问根、再依次访问各子树的顺序输出 N 叉树。

Python 3 推荐先看[基础解](main.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/n-ary-tree-preorder-traversal/submissions/764148702/) | 39/39 | 59 ms | 69.68% | 20.9 MB | 16.49% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/n-ary-tree-preorder-traversal/submissions/764161849/) | 39/39 | 64 ms | 35.11% | 20.6 MB | 75.27% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 逆序入栈，按从左到右的顺序访问孩子

弹出一个节点就记录它的值，将它的孩子从右向左压入栈。左侧孩子最后入栈，所以会最先被访问。

### 为什么成立

栈顶始终对应前序遍历接下来需要处理的子树根。当前子树的后代会压在右侧兄弟之前，保证先完成整棵子树。

时间复杂度为 `O(n)`，辅助空间为 `O(n) 最坏情况`。

### 边界条件

直接按自然顺序压入孩子会把同层兄弟的访问顺序反过来。根为空时直接返回空列表。

### Python 3 · 基础解

```python
class Solution:
    def preorder(self, root):
        if not root:
            return []
        stack = [root]
        ans = []
        while stack:
            node = stack.pop()
            ans.append(node.val)
            stack.extend(reversed(node.children))
        return ans
```

## 用每层一个迭代器保存遍历进度

显式栈中只保存当前路径上各层的孩子迭代器。取到孩子时立刻输出并进入其下层，迭代器耗尽时才回到父层。

同层孩子按原序依次被取出。一个孩子的所有后代都会在取下一个兄弟之前处理完，因此符合前序遍历。

时间为 O(n)，辅助空间为 O(h)，h 为树高。根有大量孩子时也只需保存一个孩子列表迭代器，不必一次性把所有节点压栈。

### Python 3 · 对照解

```python
class Solution:
    def preorder(self, root):
        if not root:
            return []
        ans = []
        stack = [iter([root])]
        while stack:
            node = next(stack[-1], None)
            if node is None:
                stack.pop()
            else:
                ans.append(node.val)
                if node.children:
                    stack.append(iter(node.children))
        return ans
```

## C++ 与 Java 的实现细节

栈先进后出，把子节点按从右到左的顺序入栈，下一次就先访问最左孩子。每个节点只处理一次，时间 O(n)，显式栈最坏 O(n)。

### C++

```cpp
class Solution {
public:
    vector<int> preorder(Node* root) {
        vector<int> ans;
        if (!root) return ans;
        vector<Node*> st{root};
        while (!st.empty()) {
            auto p = st.back();
            st.pop_back();
            ans.push_back(p->val);
            for (auto i = p->children.rbegin(); i != p->children.rend(); i++)
                st.push_back(*i);
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> preorder(Node root) {
        List<Integer> out = new ArrayList<>();
        if (root == null) return out;
        Deque<Node> st = new ArrayDeque<>();
        st.push(root);
        while (!st.isEmpty()) {
            Node p = st.pop();
            out.add(p.val);
            if (p.children == null) continue;
            for (int i = p.children.size() - 1; i >= 0; i--)
                st.push(p.children.get(i));
        }
        return out;
    }
}
```

## 本地复核

基础解 通过 2 + 47 组、对照解 通过 2 + 47 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
