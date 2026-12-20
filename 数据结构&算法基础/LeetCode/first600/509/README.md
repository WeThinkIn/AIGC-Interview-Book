# 509. 斐波那契数

简单 · 算法 · [原题](https://leetcode.cn/problems/fibonacci-number/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../508/README.md) · [下一题](../510/README.md)

返回从零开始编号的第 n 个斐波那契数。

Python 3 推荐先看[基础解](main.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/fibonacci-number/submissions/764053058/) | 31/31 | 49 ms | 56.24% | 18.7 MB | 99.93% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/fibonacci-number/submissions/764160801/) | 31/31 | 50 ms | 51.43% | 19.1 MB | 22.18% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 滚动维护相邻两项

让两个变量始终保存相邻项，每轮同时替换为后一项与两项之和。

### 为什么成立

初始对应第零项和第一项，递推关系保证每次替换都将下标增加一，因此 n 次替换后首变量就是所求。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

n 为零时无需迭代。题目上界为 30，无需缓存前面的所有项。

### Python 3 · 基础解

```python
class Solution:
    def fib(self, n):
        a, b = 0, 1
        for _ in range(n):
            a, b = b, a + b
        return a
```

## 沿下标二进制执行斐波那契倍增

维护当前二进制前缀对应的相邻两项，每读入一位先用倍增公式得到两倍下标处的项，再按这一位决定是否前进一步。

若已知第 k 项 a 与第 k 加一项 b，递推式给出第 2k 项为 a 乘以二倍 b 减 a，第 2k 加一项为两项平方和。逐位更新后正好到达目标下标。

时间为 O(log(n+1)) 次算术运算，辅助空间为 O(1)，在题设整数范围内。下标为零时无需执行循环，返回初始值零。

### Python 3 · 对照解

```python
class Solution:
    def fib(self, n):
        a, b = 0, 1
        for i in range(n.bit_length() - 1, -1, -1):
            p = a * (2 * b - a)
            q = a * a + b * b
            a, b = (q, p + q) if n >> i & 1 else (p, q)
        return a
```

## C++ 与 Java 的实现细节

先保存第零项和第一项，每次把这一对同时推进一位。题目限制 n 至多为 30，在 32 位内就能精确计算。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int fib(int n) {
        int a = 0, b = 1;
        for (int i = 0; i < n; i++) {
            int next = a + b;
            a = b;
            b = next;
        }
        return a;
    }
};
```

### Java

```java
class Solution {
    public int fib(int n) {
        int a = 0, b = 1;
        for (int i = 0; i < n; i++) {
            int next = a + b;
            a = b;
            b = next;
        }
        return a;
    }
}
```

## 本地复核

基础解 通过 3 + 50 组、对照解 通过 3 + 50 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
