# 441. 排列硬币

简单 · 算法 · [原题](https://leetcode.cn/problems/arranging-coins/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../440/README.md) · [下一题](../442/README.md)

逐行依次放一枚、两枚、三枚硬币，求 n 枚硬币能放满多少行。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/arranging-coins/submissions/764049533/) | 1336/1336 | 0 ms | 100.00% | 19.2 MB | 11.48% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 求三角数不等式的整数根

填满 k 行需要 k(k+1)/2 枚，把不等式配方得到 (2k+1)²≤8n+1，直接取整数平方根。

### 为什么成立

左侧随非负整数 k 严格递增，满足条件的最大 k 即为正根向下取整。先对根号取整再做整除不改变最终结果。

时间复杂度为 `O(1)，按定宽整数计`，辅助空间为 `O(1)`。

### 边界条件

使用整数平方根避免在恰好放满时因浮点误差少算一行。

### Python 3

```python
from math import isqrt


class Solution:
    def arrangeCoins(self, n):
        return (isqrt(8 * n + 1) - 1) // 2
```

## C++ 与 Java 的实现细节

求满足 k(k+1)/2 不超过 n 的最大整数，取正根的整数部分。题面 32 位范围下双精度足以区分相邻的三角数。时间和空间均为 O(1)。

### C++

```cpp
class Solution {
public:
    int arrangeCoins(int n) {
        return (int)((sqrt(8.0 * n + 1) - 1) / 2);
    }
};
```

### Java

```java
class Solution {
    public int arrangeCoins(int n) {
        return (int) ((Math.sqrt(8.0 * n + 1) - 1) / 2);
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
