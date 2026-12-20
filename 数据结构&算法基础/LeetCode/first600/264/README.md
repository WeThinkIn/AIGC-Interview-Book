# 264. 丑数 II

中等 · 算法 · [原题](https://leetcode.cn/problems/ugly-number-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../263/README.md) · [下一题](../265/README.md)

求第 n 个只含质因数二、三、五的正整数，序列从一开始。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/ugly-number-ii/submissions/764040212/) | 596/596 | 44 ms | 50.32% | 19.3 MB | 27.23% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/ugly-number-ii/submissions/764145596/) | 596/596 | 29 ms | 99.04% | 19.2 MB | 63.56% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 合并二倍、三倍与五倍三个递增序列

对已有丑数分别乘二、三、五形成三个递增候选序列。用三个下标标记各序列中第一个尚未输出的值，每步取最小值。

### 为什么成立

每个大于一的丑数除去任意一个质因数后仍为更小的丑数，因此必来自这三个序列之一。最小未输出项就是下一个丑数。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

同一数可能由多个序列生成。所有命中的下标都要前进，不能用互斥的分支。

### Python 3 · 基础解

```python
class Solution:
    def nthUglyNumber(self, n):
        values = [1]
        a = b = c = 0
        for _ in range(1, n):
            x = min(values[a] * 2, values[b] * 3, values[c] * 5)
            values.append(x)
            if values[a] * 2 == x:
                a += 1
            if values[b] * 3 == x:
                b += 1
            if values[c] * 5 == x:
                c += 1
        return values[-1]
```

## 保留三条倍数序列当前的候选值

以一为起点缓存三条倍数序列的首个未用值。每次选择最小者，只重新计算本轮被取走的候选。

除了最小值一，每个合法数都能除以 2、3、5 中的一个得到更小的合法数。因此三条有序序列覆盖所有后继，取最小并同时推进所有相等项能保持严格递增。

时间为 O(n)，辅助空间为 O(n)。六同时来自二的倍数和三的倍数，两个指针都要移动。n 为一时直接读取初始值。

### Python 3 · 对照解

```python
class Solution:
    def nthUglyNumber(self, n):
        values = [1] * n
        a = b = c = 0
        x, y, z = 2, 3, 5
        for i in range(1, n):
            nxt = x if x < y else y
            if z < nxt:
                nxt = z
            values[i] = nxt
            if x == nxt:
                a += 1
                x = values[a] * 2
            if y == nxt:
                b += 1
                y = values[b] * 3
            if z == nxt:
                c += 1
                z = values[c] * 5
        return values[-1]
```

## C++ 与 Java 的实现细节

分别维护乘 2、3、5 三条有序序列的首个未使用位置。最小值可能来自多个序列，所有命中位置都要前进。用 64 位比较候选积，时间和空间均为 O(n)。

### C++

```cpp
class Solution {
public:
    int nthUglyNumber(int n) {
        vector<long long> a(n);
        a[0] = 1;
        int i = 0, j = 0, k = 0;
        for (int p = 1; p < n; p++) {
            long long x = min(a[i] * 2, min(a[j] * 3, a[k] * 5));
            a[p] = x;
            if (a[i] * 2 == x) i++;
            if (a[j] * 3 == x) j++;
            if (a[k] * 5 == x) k++;
        }
        return (int)a[n - 1];
    }
};
```

### Java

```java
class Solution {
    public int nthUglyNumber(int n) {
        long[] a = new long[n];
        a[0] = 1;
        int i = 0, j = 0, k = 0;
        for (int p = 1; p < n; p++) {
            long x = Math.min(a[i] * 2, Math.min(a[j] * 3, a[k] * 5));
            a[p] = x;
            if (a[i] * 2 == x) i++;
            if (a[j] * 3 == x) j++;
            if (a[k] * 5 == x) k++;
        }
        return (int) a[n - 1];
    }
}
```

## 本地复核

基础解 通过 2 + 11 组、对照解 通过 2 + 11 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
