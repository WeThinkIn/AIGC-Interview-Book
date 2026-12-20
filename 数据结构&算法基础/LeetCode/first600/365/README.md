# 365. 水壶问题

中等 · 算法 · [原题](https://leetcode.cn/problems/water-and-jug-problem/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../364/README.md) · [下一题](../366/README.md)

有两只容量固定的水壶，可以装满、倒空或互相倒水，判断能否得到指定总体积。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/water-and-jug-problem/submissions/764045920/) | 32/32 | 0 ms | 100.00% | 19 MB | 96.71% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用最大公约数判断能否量取目标水量

先检查两壶总容量上界。每次装满或倒空只能引入两壶容量的整数组合，互倒不改变总水量，因此再检查目标是否为容量最大公约数的倍数。

### 为什么成立

每只壶的水量始终是公约数的倍数。设小壶容量为 a，大壶为 b，反复装满小壶倒向大壶，在大壶装满时清空并继续倒。小壶每次倒空后，大壶中的余量依次为 ka 对 b 的余数，遍历小于 b 的全部公约数倍数。目标等于 b 时装满大壶即可，超过 b 时先在大壶留出目标减 a 的量，再装满小壶。

时间复杂度为 `O(log(min(x,y)+1))`，辅助空间为 `O(1)`。

### 边界条件

目标为零时两壶直接留空即可。即使能被最大公约数整除，超过总容量仍不可能。

### Python 3

```python
from math import gcd


class Solution:
    def canMeasureWater(self, x, y, target):
        return target <= x + y and (target == 0 or target % gcd(x, y) == 0)
```

## C++ 与 Java 的实现细节

总容量不能小于目标。任一次倒水得到的水量都是两容量最大公约数的倍数，反复装满、倾倒和清空可以达到容量范围内的这些倍数。辗转相除耗时 O(log min(x,y))，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool canMeasureWater(int x, int y, int target) {
        if (target == 0) return true;
        if ((long long)x + y < target) return false;
        while (y != 0) {
            int t = x % y;
            x = y;
            y = t;
        }
        return x != 0 && target % x == 0;
    }
};
```

### Java

```java
class Solution {
    public boolean canMeasureWater(int x, int y, int target) {
        if (target == 0) return true;
        if ((long) x + y < target) return false;
        while (y != 0) {
            int t = x % y;
            x = y;
            y = t;
        }
        return x != 0 && target % x == 0;
    }
}
```

## 本地复核

Python 3 通过 1 + 1300 组、C++ 通过 1 + 9 组、Java 通过 1 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
