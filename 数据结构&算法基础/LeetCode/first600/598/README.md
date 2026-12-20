# 598. 区间加法 II

简单 · 算法 · [原题](https://leetcode.cn/problems/range-addition-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../597/README.md) · [下一题](../599/README.md)

每次给左上角矩形统一加一，求最后最大值有多少个位置。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/range-addition-ii/submissions/764149084/) | 69/69 | 0 ms | 100.00% | 20.2 MB | 53.10% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 求共享左上角的矩形交集

分别收缩行数和列数的上限，最终两者相乘就是所有操作覆盖到的公共面积。

### 为什么成立

每次操作都包含左上角，最大值等于操作总数。只有同时属于所有操作矩形的位置才能达到最大值，交集的边界就是两个方向的各自最小值。

时间复杂度为 `O(k)，k 为操作数`，辅助空间为 `O(1)`。

### 边界条件

没有操作时整个矩阵都为零，用原行列数初始化自然覆盖这种情况。

### Python 3

```python
class Solution:
    def maxCount(self, m, n, ops):
        for a, b in ops:
            if a < m:
                m = a
            if b < n:
                n = b
        return m * n
```

## C++ 与 Java 的实现细节

每次操作都覆盖左上角。所有操作的交集获得最大增量，其长宽分别取两个方向的最小边界。没有操作时保留整个矩阵。时间 O(操作次数)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int maxCount(int m, int n, vector<vector<int>>& ops) {
        for (auto& p : ops) {
            m = min(m, p[0]);
            n = min(n, p[1]);
        }
        return m * n;
    }
};
```

### Java

```java
class Solution {
    public int maxCount(int m, int n, int[][] ops) {
        for (int[] p : ops) {
            m = Math.min(m, p[0]);
            n = Math.min(n, p[1]);
        }
        return m * n;
    }
}
```

## 本地复核

Python 3 通过 3 + 50 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
