# 219. 存在重复元素 II

简单 · 算法 · [原题](https://leetcode.cn/problems/contains-duplicate-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../218/README.md) · [下一题](../220/README.md)

判断是否存在值相同且下标距离不超过 k 的两个不同元素。

Python 3 推荐先看[基础解](main.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/contains-duplicate-ii/submissions/764042565/) | 72/72 | 55 ms | 51.26% | 35.8 MB | 82.73% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/contains-duplicate-ii/submissions/764145190/) | 72/72 | 75 ms | 16.91% | 38.7 MB | 38.38% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 只保留最近 k 个元素

读到新元素时先查前面至多 k 个值组成的集合，然后将新值加入，移出下一轮不再可用的最早元素。

### 为什么成立

若尚未返回真，当前窗口内必无重复，移出一个值不会误删仍在窗口的副本。每个合法配对都会在较晚的位置被检查。

时间复杂度为 `平均 O(n)`，辅助空间为 `O(min(n,k))`。

### 边界条件

先查询再淘汰，才能发现距离恰为 k 的配对。k 为零时不可能满足不同下标。

### Python 3 · 基础解

```python
class Solution:
    def containsNearbyDuplicate(self, nums, k):
        if k == 0:
            return False
        window = set()
        for i, x in enumerate(nums):
            if x in window:
                return True
            window.add(x)
            if i >= k:
                window.remove(nums[i - k])
        return False
```

## 记录每个数上次出现的位置

用字典保存每个值最近的下标。读到相同值时先比较距离，再把下标改成当前位置。

在所有同值前驱中，最近的那个距离最短。若它仍然超过 k，其余位置也不可能合格。

时间为 期望 O(n)，辅助空间为 O(n)。k 为零时无解。保留全部不同值的最近位置可以省去每轮移除过期元素的操作，但可能多用空间。

### Python 3 · 对照解

```python
class Solution:
    def containsNearbyDuplicate(self, nums, k):
        if not k:
            return False
        last = {}
        for i, x in enumerate(nums):
            if i - last.get(x, -k - 1) <= k:
                return True
            last[x] = i
        return False
```

## C++ 与 Java 的实现细节

集合在检查当前值前只含前 k 个位置。若已有重复就立即结束，因此移出旧值时不用另外维护次数。期望时间 O(n)，空间 O(min(n,k+1))。

### C++

```cpp
class Solution {
public:
    bool containsNearbyDuplicate(vector<int>& nums, int k) {
        if (!k) return false;
        unordered_set<int> window;
        for (int i = 0; i < nums.size(); i++) {
            if (i > k) window.erase(nums[i - k - 1]);
            if (!window.insert(nums[i]).second) return true;
        }
        return false;
    }
};
```

### Java

```java
class Solution {
    public boolean containsNearbyDuplicate(int[] nums, int k) {
        if (k == 0) return false;
        Set<Integer> window = new HashSet<>();
        for (int i = 0; i < nums.length; i++) {
            if (i > k) window.remove(nums[i - k - 1]);
            if (!window.add(nums[i])) return true;
        }
        return false;
    }
}
```

## 本地复核

基础解 通过 3 + 100 组、对照解 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
