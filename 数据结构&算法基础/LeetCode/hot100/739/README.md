# 739. 每日温度

Hot 100 · 第 72 题 · 栈

中等 · 算法 · [原题](https://leetcode.cn/problems/daily-temperatures/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../394/README.md) · [下一题](../84/README.md)

对每一天，求距离下一次升温还要等待多少天。

**数据范围与要求**　共有 1 到 100,000 天，气温为 30 到 100 的整数。只有严格升温才算命中，某天之后没有更高气温时填 0。

Python 3 本次推荐[对照解](variant.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[对照解](Alternative.java)。与内存击败率最高的版本相比，时间击败率高 2.79 个百分点，内存击败率低 0.17 个百分点。官网显示的内存均为 103.1 MB，此处按击败率区分。若优先内存，可看[基础解](Solution.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/daily-temperatures/submissions/764029986/) | 48/48 | 91 ms | 65.62% | 28.2 MB | 27.96% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/daily-temperatures/submissions/764236812/) | 48/48 | 71 ms | 99.93% | 27.5 MB | 95.01% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/daily-temperatures/submissions/764186400/) | 48/48 | 12 ms | 96.66% | 100.4 MB | 98.28% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/daily-temperatures/submissions/764236825/) | 48/48 | 13 ms | 95.70% | 100.5 MB | 93.05% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/daily-temperatures/submissions/764186457/) | 48/48 | 9 ms | 97.21% | 103.1 MB | 52.84% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/daily-temperatures/submissions/764236852/) | 48/48 | 7 ms | 100.00% | 103.1 MB | 52.67% |

</div>

## 用单调栈等待第一次更高的温度

栈中保存尚未得到答案的日期下标，温度从底到顶非递增。新温度高于栈顶时逐个弹出，答案为当前下标减去旧下标。

### 手推一例

输入为 `temperatures = [70,70,68,72,71]`。

输出 `[3,2,1,0,0]`。

第二天与第一天等温，不能结算。第 4 天升到 72 时，前三个等待天数依次确定为 3、2、1。后两天都等不到更高温度。

### 为什么成立

某天下标能留在栈中，说明此前没有遇到严格更暖的一天。第一次被弹出时当前温度恰好满足条件，因此得到的距离最小。每个下标至多进出栈各一次。

时间复杂度为 `O(n)`，辅助空间为 `O(n)`。

### 边界条件

相同温度不算升温。输入 [30,30,31] 应输出 [2,1,0]，不能在第二天把第一天弹出。

### 如何选解法

正向扫描适合每天读入新温度，遇到更热的一天就能结算之前未定的位置。反向扫描需要先拿到整个序列，却可以直接利用输出数组里的等待距离跳过较冷的日子。相同气温不能结算，若下一步距离为 0 还必须防止原地循环。

### Python 3 · 基础解

```python
class Solution:
    def dailyTemperatures(self, temperatures):
        result = [0] * len(temperatures)
        waiting = []
        for i, t in enumerate(temperatures):
            while waiting and temperatures[waiting[-1]] < t:
                prev = waiting.pop()
                result[prev] = i - prev
            waiting.append(i)
        return result
```

## Python 3 · 用已经算出的等待天数向前跳

从右向左维护后缀最高温。若今天低于后缀最高温，右边必有更热日。检查到不够热的一天时，直接跳到它的下一个更热日，跳过的日期都不够热。每个被跳过的候选都从后缀的递增候选链中移除，后续不再访问。因此总时间 O(n)，不计返回数组的辅助空间 O(1)。

### Python 3 · 对照解

```python
class Solution:
    def dailyTemperatures(self, temperatures):
        n = len(temperatures)
        ans = [0] * n
        highest = -1
        for i in range(n - 1, -1, -1):
            x = temperatures[i]
            if x >= highest:
                highest = x
                continue
            j = i + 1
            while temperatures[j] <= x:
                j += ans[j]
            ans[i] = j - i
        return ans
```

## C++ 与 Java 的实现细节

从右向左处理，当前温度不低于栈顶温度时，较远的那天就不可能成为左边任何位置的首个更热日。等温也要弹栈。C++ 的栈只保留温度严格递增的下标。Java 采用数组栈，容量按温度范围和输入长度中较小者分配。每个下标至多进出一次，时间 O(n)，除结果外空间 O(min(n,71))，这里用到题设的 30 至 100 度范围。

### C++ · 基础解

```cpp
class Solution {
public:
    vector<int> dailyTemperatures(vector<int>& temperatures) {
        int n = temperatures.size();
        vector<int> answer(n), pending;
        for (int i = n - 1; i >= 0; --i) {
            while (!pending.empty() && temperatures[pending.back()] <= temperatures[i])
                pending.pop_back();
            if (!pending.empty()) answer[i] = pending.back() - i;
            pending.push_back(i);
        }
        return answer;
    }
};
```

## C++ · 用已经算出的等待天数向前跳

从右向左维护后缀最高温。若今天低于后缀最高温，右边必有更热日。检查到不够热的一天时，直接跳到它的下一个更热日，跳过的日期都不够热。每个被跳过的候选都从后缀的递增候选链中移除，后续不再访问。因此总时间 O(n)，不计返回数组的辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    vector<int> dailyTemperatures(vector<int>& temperatures) {
        int n = temperatures.size(), highest = -1;
        vector<int> answer(n);
        for (int i = n - 1; i >= 0; --i) {
            if (temperatures[i] >= highest) {
                highest = temperatures[i];
                continue;
            }
            int j = i + 1;
            while (temperatures[j] <= temperatures[i])
                j += answer[j];
            answer[i] = j - i;
        }
        return answer;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int[] dailyTemperatures(int[] temperatures) {
        int n = temperatures.length;
        int[] answer = new int[n], pending = new int[Math.min(n, 71)];
        int size = 0;
        for (int i = n - 1; i >= 0; --i) {
            while (size > 0 && temperatures[pending[size - 1]] <= temperatures[i])
                --size;
            if (size > 0) answer[i] = pending[size - 1] - i;
            pending[size++] = i;
        }
        return answer;
    }
}
```

## Java · 用已经算出的等待天数向前跳

从右向左维护后缀最高温。若今天低于后缀最高温，右边必有更热日。检查到不够热的一天时，直接跳到它的下一个更热日，跳过的日期都不够热。每个被跳过的候选都从后缀的递增候选链中移除，后续不再访问。因此总时间 O(n)，不计返回数组的辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public int[] dailyTemperatures(int[] temperatures) {
        int n = temperatures.length, highest = -1;
        int[] answer = new int[n];
        for (int i = n - 1; i >= 0; --i) {
            int x = temperatures[i];
            if (x >= highest) {
                highest = x;
                continue;
            }
            int j = i + 1;
            while (temperatures[j] <= x)
                j += answer[j];
            answer[i] = j - i;
        }
        return answer;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 3,279 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 739` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
