# 120. 三角形最小路径和

中等 · 算法 · [原题](https://leetcode.cn/problems/triangle/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../119/README.md) · [下一题](../121/README.md)

每一步只能沿三角形中相邻的两个下方位置移动，求从顶到底的最小路径和。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/triangle/submissions/764037290/) | 46/46 | 2 ms | 78.62% | 19.9 MB | 70.02% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从底边向上合并两个后继的最小代价

把最底一排视为已知的后缀代价。从倒数第二排开始，把每个位置与其下方两个候选中较小的累积值相加。

### 为什么成立

固定当前位置后，所有合法路径必向下方的两个后继之一移动。两边后缀都已经最优，取较小者得到经过当前位置的最优值。

时间复杂度为 `O(n²)`，辅助空间为 `O(1)`。

### 边界条件

n 是行数。原地计算会改变三角形内容，若要保留输入，可以另用一行数组。

### Python 3

```python
class Solution:
    def minimumTotal(self, triangle):
        for i in range(len(triangle) - 2, -1, -1):
            below = triangle[i + 1]
            for j in range(i + 1):
                triangle[i][j] += min(below[j], below[j + 1])
        return triangle[0][0]
```

## C++ 与 Java 的实现细节

从底向上求当前位置到终点的最短路径。C++ 将最后一行当作滚动数组，额外空间 O(1) 并改写输入。Java 独立分配 O(n) 缓冲。两版时间 O(n²)。

### C++

```cpp
class Solution {
public:
    int minimumTotal(vector<vector<int>>& triangle) {
        auto& dp = triangle.back();
        for (int i = int(triangle.size()) - 2; i >= 0; --i)
            for (int j = 0; j <= i; j++) dp[j] = triangle[i][j] + min(dp[j], dp[j + 1]);
        return dp[0];
    }
};
```

### Java

```java
class Solution {
    public int minimumTotal(List<List<Integer>> triangle) {
        int n = triangle.size();
        int[] dp = new int[n + 1];
        for (int i = n - 1; i >= 0; i--) {
            List<Integer> row = triangle.get(i);
            for (int j = 0; j <= i; j++) dp[j] = row.get(j) + Math.min(dp[j], dp[j + 1]);
        }
        return dp[0];
    }
}
```

## 本地复核

Python 3 通过 2 + 85 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
