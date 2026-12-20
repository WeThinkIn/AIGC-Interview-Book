# 319. 灯泡开关

中等 · 算法 · [原题](https://leetcode.cn/problems/bulb-switcher/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../318/README.md) · [下一题](../320/README.md)

第 i 轮切换所有 i 的倍数编号的灯，求最终亮灯数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/bulb-switcher/submissions/764044474/) | 35/35 | 0 ms | 100.00% | 19.1 MB | 33.77% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 统计完全平方数

把每盏灯的切换次数看作其编号的正因子个数，直接计算不超过 n 的完全平方数数量。

### 为什么成立

因子 d 与编号除以 d 的商成对出现，只有完全平方数的平方根与自身配对。因子数为奇数的灯最终亮起，数量等于 n 的整数平方根。

时间复杂度为 `O(1)，按定宽整数计`，辅助空间为 `O(1)`。

### 边界条件

编号从 1 开始。使用整数平方根可避免浮点开方在平方数附近的舍入误差。

### Python 3

```python
from math import isqrt


class Solution:
    def bulbSwitch(self, n):
        return isqrt(n)
```

## C++ 与 Java 的实现细节

开关次数等于编号的正因子数。只有完全平方数有一个不能配成两项的平方根，因此只统计不超过 n 的正平方数。定长整数下时间和空间均为 O(1)。

### C++

```cpp
class Solution {
public:
    int bulbSwitch(int n) {
        return (int)sqrt(n);
    }
};
```

### Java

```java
class Solution {
    public int bulbSwitch(int n) {
        return (int) Math.sqrt(n);
    }
}
```

## 本地复核

Python 3 通过 3 + 75 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
