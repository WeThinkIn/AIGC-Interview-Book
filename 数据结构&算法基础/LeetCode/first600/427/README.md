# 427. 建立四叉树

中等 · 算法 · [原题](https://leetcode.cn/problems/construct-quad-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../426/README.md) · [下一题](../428/README.md)

把边长为二的幂的二值方阵压缩为四叉树，同值区域用一个叶节点表示。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/construct-quad-tree/submissions/764049007/) | 24/24 | 100 ms | 45.29% | 19.9 MB | 72.73% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/construct-quad-tree/submissions/764160046/) | 24/24 | 100 ms | 45.30% | 20.7 MB | 8.72% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 自底向上合并颜色相同的四个叶节点

将当前区域按中线分为四个象限，先求出四棵子树。当四个结果都是同值叶节点时直接保留其中一个，否则新建内部节点连接四棵子树。

### 为什么成立

单格区域一定可以直接表示。较大区域全相同当且仅当四个象限都全相同且颜色一致，这恰好是归并条件。总节点数与网格单元数同阶。

时间复杂度为 `O(n²)`，辅助空间为 `O(log n) 递归栈，不计结果树`。

### 边界条件

只比较四个根的 val 不够。内部节点的 val 没有实际含义，必须先确认四个根都是叶节点。

### Python 3 · 基础解

```python
class Solution:
    def construct(self, grid):
        def build(i, j, size):
            if size == 1:
                return Node(bool(grid[i][j]), True, None, None, None, None)
            h = size >> 1
            a, b, c, d = (
                build(i, j, h),
                build(i, j + h, h),
                build(i + h, j, h),
                build(i + h, j + h, h),
            )
            if (
                a.isLeaf
                and b.isLeaf
                and c.isLeaf
                and d.isLeaf
                and a.val == b.val == c.val == d.val
            ):
                return a
            return Node(True, False, a, b, c, d)

        return build(0, 0, len(grid))
```

## 二维前缀和识别整片叶节点

预存二维前缀和。每次构造一个正方形时，先用四个角计算其中一的数量。全零或全一直接建叶子，混合区域才递归细分。

二进制区域的和等于零或面积，当且仅当所有格子相同。其余区域必须拆分，四个象限各自递归后恰好覆盖原区域。

时间为 O(n²)，辅助空间为 O(n²)。四个孩子始终按左上、右上、左下、右下排列。大块同色时可避免生成大量临时子节点。

### Python 3 · 对照解

```python
class Solution:
    def construct(self, grid):
        n = len(grid)
        pref = [[0] * (n + 1)]
        for row in grid:
            old = pref[-1]
            vals = [0]
            s = 0
            for j, x in enumerate(row, 1):
                s += x
                vals.append(old[j] + s)
            pref.append(vals)

        def build(i, j, w):
            total = pref[i + w][j + w] - pref[i][j + w] - pref[i + w][j] + pref[i][j]
            if total == 0 or total == w * w:
                return Node(bool(total), True, None, None, None, None)
            h = w // 2
            return Node(
                False,
                False,
                build(i, j, h),
                build(i, j + h, h),
                build(i + h, j, h),
                build(i + h, j + h, h),
            )

        return build(0, 0, n)
```

## C++ 与 Java 的实现细节

二维前缀和能在常数时间内判断一个正方形是否全零或全一。纯色区域直接建叶子，否则按固定顺序划分四个象限。边长为 n 时，时间和空间 O(n²)，递归深度 O(log n)。

### C++

```cpp
class Solution {
public:
    Node* construct(vector<vector<int>>& grid) {
        int n = grid.size();
        vector<vector<int>> s(n + 1, vector<int>(n + 1));
        for (int i = 0; i < n; i++) {
            int sum = 0;
            for (int j = 0; j < n; j++) {
                sum += grid[i][j];
                s[i + 1][j + 1] = s[i][j + 1] + sum;
            }
        }
        auto dfs = [&](auto&& self, int i, int j, int w) -> Node* {
            int count = s[i + w][j + w] - s[i + w][j] - s[i][j + w] + s[i][j];
            if (!count || count == w * w) return new Node(count != 0, true);
            int h = w / 2;
            return new Node(false, false, self(self, i, j, h), self(self, i, j + h, h),
                            self(self, i + h, j, h), self(self, i + h, j + h, h));
        };
        return dfs(dfs, 0, 0, n);
    }
};
```

### Java

```java
class Solution {
    private Node dfs(int[][] s, int i, int j, int w) {
        int count = s[i + w][j + w] - s[i + w][j] - s[i][j + w] + s[i][j];
        if (count == 0 || count == w * w) return new Node(count != 0, true);
        int h = w / 2;
        return new Node(false, false, dfs(s, i, j, h), dfs(s, i, j + h, h), dfs(s, i + h, j, h),
            dfs(s, i + h, j + h, h));
    }
    public Node construct(int[][] grid) {
        int n = grid.length;
        int[][] s = new int[n + 1][n + 1];
        for (int i = 0; i < n; i++) {
            int sum = 0;
            for (int j = 0; j < n; j++) {
                sum += grid[i][j];
                s[i + 1][j + 1] = s[i][j + 1] + sum;
            }
        }
        return dfs(s, 0, 0, n);
    }
}
```

## 本地复核

基础解 通过 2 + 46 组、对照解 通过 2 + 46 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
