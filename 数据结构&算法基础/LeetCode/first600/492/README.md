# 492. 构造矩形

简单 · 算法 · [原题](https://leetcode.cn/problems/construct-the-rectangle/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../491/README.md) · [下一题](../493/README.md)

构造面积给定的整数长方形，要求长不小于宽并使两边差最小。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/construct-the-rectangle/submissions/764052159/) | 52/52 | 0 ms | 100.00% | 19 MB | 88.41% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从整数平方根向下寻找最大因子

宽从面积的整数平方根开始逐个减小，找到首个能整除面积的值，商就是对应的长。

### 为什么成立

长不小于宽意味着宽不超过平方根。当宽增加时长随之减小，两者差距缩小，因此最大的可行宽给出最小差。

时间复杂度为 `O(√A)，A 为面积`，辅助空间为 `O(1)`。

### 边界条件

完全平方数应返回两条相同的边。质数最终只能使用宽一。

### Python 3

```python
from math import isqrt


class Solution:
    def constructRectangle(self, area):
        w = isqrt(area)
        while area % w:
            w -= 1
        return [area // w, w]
```

## C++ 与 Java 的实现细节

短边不可能超过面积的平方根。从平方根的整数部分递减，首个整除的短边能让两边最接近。最坏时间 O(√area)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<int> constructRectangle(int area) {
        int w = (int)sqrt(area);
        while (area % w)
            w--;
        return {area / w, w};
    }
};
```

### Java

```java
class Solution {
    public int[] constructRectangle(int area) {
        int w = (int) Math.sqrt(area);
        while (area % w != 0)
            w--;
        return new int[] {area / w, w};
    }
}
```

## 本地复核

Python 3 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
