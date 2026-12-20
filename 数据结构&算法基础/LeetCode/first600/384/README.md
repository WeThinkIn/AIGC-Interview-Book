# 384. 打乱数组

中等 · 算法 · [原题](https://leetcode.cn/problems/shuffle-an-array/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../383/README.md) · [下一题](../385/README.md)

支持恢复数组的初始顺序，也能返回每种排列等概率出现的随机结果。

Python 3 推荐先看[基础解](main.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/shuffle-an-array/submissions/764046834/) | 8/8 | 28 ms | 34.58% | 22.5 MB | 32.92% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/shuffle-an-array/submissions/764159504/) | 8/8 | 34 ms | 16.25% | 22.2 MB | 83.33% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 保存初始顺序并在副本上做均匀洗牌

构造时保留一份原始顺序。每次操作先复制初始数组，需要打乱时调用标准库的 Fisher–Yates 洗牌。

### 为什么成立

从尾部向前依次确定每个位置。在还剩 k 个候选时等概率选择一个放入当前位置，因此任一指定排列的概率都是 1/n!。

时间复杂度为 `每次 O(n)`，辅助空间为 `保存 O(n)，洗牌额外 O(1) 不计返回数组`。

### 边界条件

恢复操作也要返回独立副本，否则调用方改动返回值后会破坏后面的重置结果。

### Python 3 · 基础解

```python
from random import shuffle


class Solution:
    def __init__(self, nums):
        self.original = nums.copy()

    def reset(self):
        return self.original.copy()

    def shuffle(self):
        result = self.original.copy()
        shuffle(result)
        return result
```

## 从不可变初始序列中无放回抽样

保存一份不可变的原始顺序。重置时转换为新列表，打乱时按原长度做无放回抽样。

第一位从全部下标等概率选择，之后每位从尚未选中的下标等概率选择，任一排列的概率均为一除以 n 的阶乘。

时间为 每次 O(n)，辅助空间为 O(n)。对返回列表的改写不会影响保存的原始状态。

### Python 3 · 对照解

```python
from random import sample


class Solution:
    def __init__(self, nums):
        self.data = tuple(nums)

    def reset(self):
        return list(self.data)

    def shuffle(self):
        return sample(self.data, len(self.data))
```

## C++ 与 Java 的实现细节

保留原数组副本，每次从原始顺序开始做 Fisher–Yates 洗牌。第 i 步从剩下的 i+1 个位置中等概率挑选，因而每种排列具有相同的选择路径概率。返回副本需要 O(n) 时间和空间，洗牌过程另用 O(1) 空间。

### C++

```cpp
class Solution {
    vector<int> original;
    mt19937 rng{random_device{}()};

public:
    Solution(vector<int>& nums) : original(nums) {}
    vector<int> reset() {
        return original;
    }
    vector<int> shuffle() {
        auto a = original;
        std::shuffle(a.begin(), a.end(), rng);
        return a;
    }
};
```

### Java

```java
class Solution {
    private final int[] original;
    public Solution(int[] nums) {
        original = nums.clone();
    }
    public int[] reset() {
        return original.clone();
    }
    public int[] shuffle() {
        int[] a = original.clone();
        var rand = java.util.concurrent.ThreadLocalRandom.current();
        for (int i = a.length - 1; i > 0; i--) {
            int j = rand.nextInt(i + 1), x = a[i];
            a[i] = a[j];
            a[j] = x;
        }
        return a;
    }
}
```

## 本地复核

基础解 通过 1 + 46 组、对照解 通过 1 + 46 组、C++ 通过 1 + 3 组、Java 通过 1 + 3 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
