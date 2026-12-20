# 562. 矩阵中最长的连续1线段

中等 · 算法 · [原题](https://leetcode.cn/problems/longest-line-of-consecutive-one-in-matrix/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../561/README.md) · [下一题](../563/README.md)

求二进制矩阵沿水平、垂直和两条对角方向的最长全一线段。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0562.Longest%20Line%20of%20Consecutive%20One%20in%20Matrix/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 四方向滚动计数

逐行从左向右扫描，在一格为一时把四个前驱方向的连续长度分别加一。额外保存上一行左上角的旧值。

### 为什么成立

每条线段在其扫描顺序最后一格结束，该格的对应计数正好等于以它为终点能延伸的最大长度。

时间复杂度为 `O(mn)`，辅助空间为 `O(n)`。

### 边界条件

遇零四项都需重置。右上角的旧值尚未覆盖，左上角旧值则要在更新前保存。

### Python 3

```python
class Solution:
    def longestLine(self, mat):
        n = len(mat[0])
        vert = [0] * n
        diag = [0] * (n + 1)
        back = [0] * (n + 1)
        best = 0
        for row in mat:
            horizontal = last = 0
            for j, x in enumerate(row):
                old = diag[j]
                if x:
                    horizontal += 1
                    vert[j] += 1
                    diag[j] = last + 1
                    back[j] = back[j + 1] + 1
                    best = max(best, horizontal, vert[j], diag[j], back[j])
                else:
                    horizontal = vert[j] = diag[j] = back[j] = 0
                last = old
        return best
```

## C++ 与 Java 的实现细节

按行扫描时同时累计横向、纵向和两条对角线的连续长度。主对角线用一个临时量保留左上角，反对角线直接读取尚未覆盖的右上角。遇零四个方向一起清空。时间 O(mn)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int longestLine(vector<vector<int>>& mat) {
        int n = mat[0].size(), ans = 0;
        vector<int> up(n), diag(n), anti(n + 1);
        for (auto& row : mat) {
            int left = 0, prev = 0;
            for (int j = 0; j < n; j++) {
                int old = diag[j];
                if (row[j] == 0)
                    left = up[j] = diag[j] = anti[j] = 0;
                else {
                    left++;
                    up[j]++;
                    diag[j] = prev + 1;
                    anti[j] = anti[j + 1] + 1;
                    ans = max(ans, max(max(left, up[j]), max(diag[j], anti[j])));
                }
                prev = old;
            }
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int longestLine(int[][] mat) {
        int n = mat[0].length, ans = 0;
        int[] up = new int[n], diag = new int[n], anti = new int[n + 1];
        for (int[] row : mat) {
            int left = 0, prev = 0;
            for (int j = 0; j < n; j++) {
                int old = diag[j];
                if (row[j] == 0)
                    left = up[j] = diag[j] = anti[j] = 0;
                else {
                    left++;
                    up[j]++;
                    diag[j] = prev + 1;
                    anti[j] = anti[j + 1] + 1;
                    ans =
                        Math.max(ans, Math.max(Math.max(left, up[j]), Math.max(diag[j], anti[j])));
                }
                prev = old;
            }
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 100 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
