# 361. 轰炸敌人

中等 · 算法 · [原题](https://leetcode.cn/problems/bomb-enemy/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../360/README.md) · [下一题](../362/README.md)

在一个空格放置炸弹，攻击到墙为止的同行与同列敌人，求最大消灭数。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0361.Bomb%20Enemy/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 复用两堵墙之间整段的敌人数

沿行扫描，只在进入一个新的无墙横段时重算本段敌人数。各列也只在进入新竖段时更新一次，空格的两个计数相加。

### 为什么成立

同一无墙段内任何格子都能看到该段所有敌人。横竖段只在放置炸弹的空格相交，所以敌人数不会重复。

时间复杂度为 `O(mn)`，辅助空间为 `O(n)，n 为列数`。

### 边界条件

每段只在起点扫描一次。全是墙或没有空格时答案为零。

### Python 3

```python
class Solution:
    def maxKilledEnemies(self, grid):
        if not grid:
            return 0
        m, n = len(grid), len(grid[0])
        col = [0] * n
        ans = row = 0
        for i in range(m):
            for j in range(n):
                if j == 0 or grid[i][j - 1] == "W":
                    row = 0
                    k = j
                    while k < n and grid[i][k] != "W":
                        row += grid[i][k] == "E"
                        k += 1
                if i == 0 or grid[i - 1][j] == "W":
                    col[j] = 0
                    k = i
                    while k < m and grid[k][j] != "W":
                        col[j] += grid[k][j] == "E"
                        k += 1
                if grid[i][j] == "0":
                    ans = max(ans, row + col[j])
        return ans
```

## C++ 与 Java 的实现细节

只有进入一个被墙分隔的新行段或列段时才重新统计敌人数。段内每个空格复用这两个计数，行列交点是空格，无需去重。时间 O(mn)，空间 O(n)。

### C++

```cpp
class Solution {
public:
    int maxKilledEnemies(vector<vector<char>>& grid) {
        int m = grid.size();
        if (m == 0) return 0;
        int n = grid[0].size(), ans = 0, row = 0;
        vector<int> col(n);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                if (j == 0 || grid[i][j - 1] == 'W') {
                    row = 0;
                    for (int p = j; p < n && grid[i][p] != 'W'; p++)
                        if (grid[i][p] == 'E') row++;
                }
                if (i == 0 || grid[i - 1][j] == 'W') {
                    col[j] = 0;
                    for (int p = i; p < m && grid[p][j] != 'W'; p++)
                        if (grid[p][j] == 'E') col[j]++;
                }
                if (grid[i][j] == '0') ans = max(ans, row + col[j]);
            }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int maxKilledEnemies(char[][] grid) {
        int m = grid.length;
        if (m == 0) return 0;
        int n = grid[0].length, ans = 0, row = 0;
        int[] col = new int[n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                if (j == 0 || grid[i][j - 1] == 'W') {
                    row = 0;
                    for (int p = j; p < n && grid[i][p] != 'W'; p++)
                        if (grid[i][p] == 'E') row++;
                }
                if (i == 0 || grid[i - 1][j] == 'W') {
                    col[j] = 0;
                    for (int p = i; p < m && grid[p][j] != 'W'; p++)
                        if (grid[p][j] == 'E') col[j]++;
                }
                if (grid[i][j] == '0') ans = Math.max(ans, row + col[j]);
            }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 200 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
