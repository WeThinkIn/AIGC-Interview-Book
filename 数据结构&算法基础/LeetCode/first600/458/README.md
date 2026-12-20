# 458. 可怜的小猪

困难 · 算法 · [原题](https://leetcode.cn/problems/poor-pigs/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../457/README.md) · [下一题](../459/README.md)

要区分 buckets 种可能，单个观测维度能表示完整轮次数加一种状态，求最少需要几个维度。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/poor-pigs/submissions/764050529/) | 26/26 | 0 ms | 100.00% | 19 MB | 76.84% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 比较独立观测能区分的状态总数

用总时长整除一轮耗时，再加一得到每个维度能取的状态数。从一种可能起逐次乘以这个数，直到覆盖全部编号。

### 为什么成立

若单个维度有 s 个取值，d 个维度至多区分 s 的 d 次幂种结果。将编号表示成 d 位的 s 进制数即可达到这个计数上界。

时间复杂度为 `O(log buckets)`，辅助空间为 `O(1)`。

### 边界条件

只有一个编号时答案是零。整数连乘避免恰好达到整次幂时的浮点取整偏差。

### Python 3

```python
class Solution:
    def poorPigs(self, buckets, minutesToDie, minutesToTest):
        states = minutesToTest // minutesToDie + 1
        capacity = 1
        amount = 0
        while capacity < buckets:
            capacity *= states
            amount += 1
        return amount
```

## C++ 与 Java 的实现细节

一只猪有每轮结束死亡或始终存活这几种可区分结果。把桶编号按这个进制编码，找到可以容纳所有桶的最小位数。以整数连乘避开对数舍入。时间 O(log buckets)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int poorPigs(int buckets, int minutesToDie, int minutesToTest) {
        int states = minutesToTest / minutesToDie + 1, capacity = 1, pigs = 0;
        while (capacity < buckets) {
            capacity *= states;
            pigs++;
        }
        return pigs;
    }
};
```

### Java

```java
class Solution {
    public int poorPigs(int buckets, int minutesToDie, int minutesToTest) {
        int states = minutesToTest / minutesToDie + 1, capacity = 1, pigs = 0;
        while (capacity < buckets) {
            capacity *= states;
            pigs++;
        }
        return pigs;
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
