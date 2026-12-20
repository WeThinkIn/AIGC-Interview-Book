# 461. 汉明距离

简单 · 算法 · [原题](https://leetcode.cn/problems/hamming-distance/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../460/README.md) · [下一题](../462/README.md)

计算两个非负整数二进制表示中不同位的数量。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/hamming-distance/submissions/764050714/) | 149/149 | 0 ms | 100.00% | 19.1 MB | 51.07% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 计算异或结果的置位数

对两个数做异或，统计结果中的二进制 1。

### 为什么成立

异或在相同位上产生零，在不同位上产生一。每个不同位置都被准确计数一次。

时间复杂度为 `O(1)，按题设定宽整数计`，辅助空间为 `O(1)`。

### 边界条件

无需显式给较短二进制串补零，整数异或已经按位权对齐。

### Python 3

```python
class Solution:
    def hammingDistance(self, x, y):
        return (x ^ y).bit_count()
```

## C++ 与 Java 的实现细节

先异或得到恰好在不同位置上为一的位掩码，再统计置位数。对 32 位整数，时间和空间均为 O(1)。

### C++

```cpp
class Solution {
public:
    int hammingDistance(int x, int y) {
        return __builtin_popcount(x ^ y);
    }
};
```

### Java

```java
class Solution {
    public int hammingDistance(int x, int y) {
        return Integer.bitCount(x ^ y);
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
