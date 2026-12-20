# 470. 用 Rand7() 实现 Rand10()

中等 · 算法 · [原题](https://leetcode.cn/problems/implement-rand10-using-rand7/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../469/README.md) · [下一题](../471/README.md)

只使用均匀返回一到七的 rand7，构造均匀返回一到十的函数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/implement-rand10-using-rand7/submissions/764051165/) | 12/12 | 150 ms | 82.41% | 21.1 MB | 81.93% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 回收拒绝采样剩余的等概率状态

两次调用得到 49 个等概率状态，前 40 个直接映射。剩余 9 个状态再接一次调用得到 63 种，取其中 60 种。最后 3 个状态再扩成 21 种，取其中 20 种。

### 为什么成立

每次接受的状态数量都能被十整除，所以取余后十个结果等概率。一轮只在最后剩一个状态时重来，平均约调用 2.19 次 rand7。

时间复杂度为 `期望 O(1)`，辅助空间为 `O(1)`。

### 边界条件

三轮扩展都从零开始编号。题面给出的 n 表示判题程序会调用多少次，不能把它当作 rand10 的参数。

### Python 3

```python
class Solution:
    def rand10(self):
        while True:
            x = (rand7() - 1) * 7 + rand7() - 1
            if x < 40:
                return x % 10 + 1
            x = (x - 40) * 7 + rand7() - 1
            if x < 60:
                return x % 10 + 1
            x = (x - 60) * 7 + rand7() - 1
            if x < 20:
                return x % 10 + 1
```

## C++ 与 Java 的实现细节

两次 rand7 产生 49 个等概率状态。前 40 个直接映射，剩余 9 个再与一次随机结果组合成 63 个状态，取其中 60 个。最后对剩余 3 个扩成的 21 个状态取 20 个，只有最后一个状态需要重来。期望时间和空间均为 O(1)。

### C++

```cpp
class Solution {
public:
    int rand10() {
        while (true) {
            int x = (rand7() - 1) * 7 + rand7() - 1;
            if (x < 40) return x % 10 + 1;
            x = (x - 40) * 7 + rand7() - 1;
            if (x < 60) return x % 10 + 1;
            x = (x - 60) * 7 + rand7() - 1;
            if (x < 20) return x % 10 + 1;
        }
    }
};
```

### Java

```java
class Solution extends SolBase {
    public int rand10() {
        while (true) {
            int x = (rand7() - 1) * 7 + rand7() - 1;
            if (x < 40) return x % 10 + 1;
            x = (x - 40) * 7 + rand7() - 1;
            if (x < 60) return x % 10 + 1;
            x = (x - 60) * 7 + rand7() - 1;
            if (x < 20) return x % 10 + 1;
        }
    }
}
```

## 本地复核

Python 3 通过 3 + 5 组、C++ 通过 3 + 5 组、Java 通过 3 + 5 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
