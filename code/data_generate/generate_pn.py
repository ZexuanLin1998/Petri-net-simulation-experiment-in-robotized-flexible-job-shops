import json
import numpy as np


def findShortestPath(start, end, 路网连接):
    节点队列 = []
    初始节点 = {
        "节点名": start,
        "前驱": None,
        "距离": 0
    }
    节点队列.append(初始节点)
    已访问节点名组 = set()
    已访问节点名组.add(start)
    while 节点队列:
        节点 = 节点队列.pop(0)

        if 节点["节点名"] == end:
            路径简写 = []
            while 节点:
                路径简写.append(节点["节点名"])
                节点 = 节点["前驱"]
            路径简写.reverse()
            return 路径简写

        for 后继节点名 in 路网连接[节点["节点名"]]:
            后继节点 = {
                "节点名": 后继节点名,
                "前驱": 节点,
                "距离": 节点['距离'] + 1
            }

            if 后继节点名 in 已访问节点名组:
                continue

            已访问节点名组.add(后继节点名)
            节点队列.append(后继节点)

    print("两点间无路径")
    raise Exception("两点间无路径")


def generate_pn(
    路网节点,
    路网连接,
    工序描述,
    装载站所在节点,
    卸载站所在节点,
    机器所在节点,
    AGV所在初始节点,
    订单个数,
    机器加工时间,
    装卸载时间,
    apf
):

    def 生成库所集():
        库所集 = []
        for i in 路网节点:
            库所 = 'p' + str(i)
            库所集.append({"id": 库所, "mark": 0, "m_target": 0, "delay": 0})
        return 库所集


    def 生成变迁集和连接集():
        变迁序号 = 0
        变迁集 = []
        连接集 = []
        for i in 路网节点:
            for j in 路网连接[i]:
                变迁 = 't' + str(变迁序号)
                变迁序号 += 1
                变迁集.append({"id": 变迁})
                前置库所 = 'p' + str(i)
                后置库所 = 'p' + str(j)
                连接集.append({"source": "", "target": "", "sour": 前置库所, "end": 变迁})
                连接集.append({"source": "", "target": "", "sour": 变迁, "end": 后置库所})
        return 变迁集, 连接集


    def 任务子网():
        库所集 = []
        变迁集 = []
        连接集 = []
        工件种类 = len(工序描述)
        变迁序号 = 0
        for i in range(工件种类):
            起始库所 = 'pss' + str(0) + '-' + str(i)
            库所集.append({"id": 起始库所, "mark": 0, "m_target": 0, "delay": 0})
            起始变迁 = 'tt' + str(变迁序号)
            变迁序号 += 1
            变迁集.append({"id": 起始变迁})
            装载站库所 = 'p' + 装载站所在节点
            连接集.append({"source": "", "target": "", "sour": 起始库所, "end": 起始变迁})
            连接集.append({"source": "", "target": "", "sour": 装载站库所, "end": 起始变迁})
            最后变迁 = 起始变迁
            加工机器数 = len(工序描述[i])
            for j in range(加工机器数 + 1):
                if j == 0:
                    最短路径 = findShortestPath(装载站所在节点, 机器所在节点[工序描述[i][j]], 路网连接)
                    k = 工序描述[i][j] + 1
                    h = 0
                elif j == 加工机器数:
                    最短路径 = findShortestPath(机器所在节点[工序描述[i][j - 1]], 卸载站所在节点, 路网连接)
                    h = 工序描述[i][j - 1] + 1
                    k = 5
                else:
                    最短路径 = findShortestPath(机器所在节点[工序描述[i][j - 1]], 机器所在节点[工序描述[i][j]], 路网连接)
                    k = 工序描述[i][j] + 1
                    h = 工序描述[i][j - 1] + 1
                变迁序号, 最后变迁 = 装载(h, i, 变迁序号, 库所集, 变迁集, 连接集, 最后变迁)
                变迁序号, 最后变迁 = 添加最短路径到集合中(最短路径, 变迁序号, 库所集, 变迁集, 连接集, 最后变迁)
                变迁序号, 最后变迁 = 卸载(k, i, 变迁序号, 库所集, 变迁集, 连接集, 最后变迁)
                if j == 加工机器数:
                    pass
                else:
                    变迁序号, 最后变迁 = 加工(k, i, 变迁序号, 库所集, 变迁集, 连接集, 最后变迁)

        return 库所集, 变迁集, 连接集


    def 加工(k, i, 变迁序号, 库所集, 变迁集, 连接集, 最后变迁):
        库所1 = 'pf' + str(k) + '-' + str(i)
        变迁1 = 'tt' + str(变迁序号)
        变迁序号 += 1
        库所2 = 'pO' + str(k) + '-' + str(i)
        变迁2 = 'tt' + str(变迁序号)
        变迁序号 += 1
        库所3 = 'pb' + str(k) + '-' + str(i)
        变迁3 = 'tt' + str(变迁序号)
        变迁序号 += 1
        机器所在库所 = 'p' + 机器所在节点[k - 1]
        库所集.append({"id": 库所1, "mark": 0, "m_target": 0, "delay": 0})
        变迁集.append({"id": 变迁1})
        库所集.append({"id": 库所2, "mark": 0, "m_target": 0, "delay": 0})
        变迁集.append({"id": 变迁2})
        库所集.append({"id": 库所3, "mark": 0, "m_target": 0, "delay": 0})
        变迁集.append({"id": 变迁3})
        连接集.append({"source": "", "target": "", "sour": 最后变迁, "end": 库所1})
        连接集.append({"source": "", "target": "", "sour": 最后变迁, "end": 机器所在库所})
        连接集.append({"source": "", "target": "", "sour": 库所1, "end": 变迁1})
        连接集.append({"source": "", "target": "", "sour": 变迁1, "end": 库所2})
        连接集.append({"source": "", "target": "", "sour": 库所2, "end": 变迁2})
        连接集.append({"source": "", "target": "", "sour": 变迁2, "end": 库所3})
        连接集.append({"source": "", "target": "", "sour": 库所3, "end": 变迁3})
        连接集.append({"source": "", "target": "", "sour": 机器所在库所, "end": 变迁3})
        最后变迁 = 变迁3

        return 变迁序号, 最后变迁


    def 装载(k, i, 变迁序号, 库所集, 变迁集, 连接集, 最后变迁):
        库所 = 'pL' + str(k) + '-' + str(i)
        变迁 = 'tt' + str(变迁序号)
        变迁序号 += 1
        库所集.append({"id": 库所, "mark": 0, "m_target": 0, "delay": 0})
        变迁集.append({"id": 变迁})
        连接集.append({"source": "", "target": "", "sour": 最后变迁, "end": 库所})
        连接集.append({"source": "", "target": "", "sour": 库所, "end": 变迁})
        最后变迁 = 变迁

        return 变迁序号, 最后变迁


    def 卸载(k, i, 变迁序号, 库所集, 变迁集, 连接集, 最后变迁):
        库所 = 'pU' + str(k) + '-' + str(i)
        变迁 = 'tt' + str(变迁序号)
        变迁序号 += 1
        库所集.append({"id": 库所, "mark": 0, "m_target": 0, "delay": 0})
        变迁集.append({"id": 变迁})
        连接集.append({"source": "", "target": "", "sour": 最后变迁, "end": 库所})
        连接集.append({"source": "", "target": "", "sour": 库所, "end": 变迁})
        最后变迁 = 变迁
        if k == 5:
            库所 = 'pss' + str(k) + '-' + str(i)
            卸载站库所 = 'p' + 卸载站所在节点
            库所集.append({"id": 库所, "mark": 0, "m_target": 0, "delay": 0})
            连接集.append({"source": "", "target": "", "sour": 最后变迁, "end": 库所})
            连接集.append({"source": "", "target": "", "sour": 最后变迁, "end": 卸载站库所})

        return 变迁序号, 最后变迁


    def 添加最短路径到集合中(最短路径, 变迁序号, 库所集, 变迁集, 连接集, 最后变迁):
        最短路径长度 = len(最短路径)
        for i in range(最短路径长度):
            库所 = 'p' + 最短路径[i]
            库所出现次数 = 判断库所出现过几次(库所, 库所集)
            库所 = 库所 + '-' + str(库所出现次数)
            变迁 = 'tt' + str(变迁序号)
            变迁序号 += 1
            库所集.append({"id": 库所, "mark": 0, "m_target": 0, "delay": 0})
            变迁集.append({"id": 变迁})
            连接集.append({"source": "", "target": "", "sour": 最后变迁, "end": 库所})
            连接集.append({"source": "", "target": "", "sour": 库所, "end": 变迁})
            最后变迁 = 变迁

        return 变迁序号, 最后变迁


    def 判断库所出现过几次(库所, 库所集):
        库所名称集合 = []
        for i in range(len(库所集)):
            库所名称 = 库所集[i]['id'][:库所集[i]['id'].find('-')]
            库所名称集合.append(库所名称)

        return 库所名称集合.count(库所)


    def 库所序列号(库所):
        for i in range(len(库所集)):
            if 库所 == 库所集[i]["id"]:
                return i
        print("没有找到对应的前置库所")


    def 生成前置矩阵():
        前置矩阵 = np.zeros((len(库所集), len(变迁集)), dtype=np.int_)
        for i in range(len(变迁集)):
            for j in range(len(连接集)):
                if 连接集[j]["end"] == 变迁集[i]["id"]:
                    前置库所 = 连接集[j]["sour"]
                    库所序列 = 库所序列号(前置库所)
                    前置矩阵[库所序列][i] = 1
        return 前置矩阵


    def 生成后置矩阵():
        后置矩阵 = np.zeros((len(库所集), len(变迁集)), dtype=np.int_)
        for i in range(len(变迁集)):
            for j in range(len(连接集)):
                if 连接集[j]["sour"] == 变迁集[i]["id"]:
                    后置库所 = 连接集[j]["end"]
                    库所序列 = 库所序列号(后置库所)
                    后置矩阵[库所序列][i] = 1
        return 后置矩阵


    def 获取m_0():
        for i in range(len(库所集)):
            if 库所集[i]['id'][0:2] == 'pC':
                库所集[i]["mark"] = 1
        AGV数量 = len(AGV所在初始节点)
        for i in range(AGV数量):
            AGV初始库所 = 'p' + AGV所在初始节点[i]
            k = 库所序列号(AGV初始库所)
            库所集[k]["mark"] = 1
            控制库所 = 'pC-' + AGV初始库所
            控制库所序列号 = 库所序列号(控制库所)
            库所集[控制库所序列号]["mark"] = 0
        订单种类 = len(订单个数)
        for i in range(订单种类):
            每种订单个数 = 订单个数[i]
            起始库所 = 'pss0-' + str(i)
            k = 库所序列号(起始库所)
            库所集[k]["mark"] = 每种订单个数
        m_0 = []
        for i in range(len(库所集)):
            m_0.append(库所集[i]["mark"])
        m_0 = np.asarray(m_0)
        return m_0


    def 获取m_target():
        订单种类 = len(订单个数)
        for i in range(订单种类):
            每种订单个数 = 订单个数[i]
            结束库所 = 'pss5-' + str(i)
            k = 库所序列号(结束库所)
            库所集[k]["m_target"] = 每种订单个数
        m_target = []
        for i in range(len(库所集)):
            m_target.append(库所集[i]["m_target"])
        m_target = np.asarray(m_target)
        return m_target


    def 获取delay():
        for i in range(len(库所集)):
            if 库所集[i]["id"][0:2] == 'pf' or 库所集[i]["id"][0:2] == 'pb' or 库所集[i]["id"][0:3] == 'pss' or 库所集[i]["id"][0:2] == 'pC':
                库所集[i]["delay"] = 0
            elif 库所集[i]["id"][0:2] == 'pL' or 库所集[i]["id"][0:2] == 'pU':
                库所集[i]["delay"] = 装卸载时间
            elif 库所集[i]["id"].count('S') == 2:
                库所集[i]["delay"] = 1
        机器数量 = len(机器加工时间)
        for i in range(机器数量):
            加工时间 = 机器加工时间[i]
            for j in range(len(库所集)):
                if 库所集[j]["id"][0:3] == 'pO' + str(i + 1):
                    库所集[j]["delay"] = 加工时间
        delay = []
        for i in range(len(库所集)):
            delay.append(库所集[i]["delay"])
        delay = np.asarray(delay)
        return delay


    def 增加控制库所():
        for i in range(len(路网库所集)):
            当前库所 = 路网库所集[i]['id']
            控制库所 = 'pC-' + 当前库所
            库所集.append({"id": 控制库所, "mark": 1, "m_target": 0, "delay": 0})
            控制库所连接(当前库所, 控制库所)
            for j in range(len(子网库所集)):
                if 子网库所集[j]['id'][:子网库所集[j]['id'].find('-')] == 当前库所:
                    控制库所连接(子网库所集[j]['id'], 控制库所)
        临时库所集 = []
        for i in range(len(库所集)):
            if 库所集[i]["id"][0:2] == 'pL' or 库所集[i]["id"][0:2] == 'pU' or 库所集[i]["id"][0:2] == 'pO':
                临时库所集.append(库所集[i]["id"][:库所集[i]['id'].find('-')])
        临时库所集 = sorted(set(临时库所集), key=临时库所集.index)
        for i in range(len(临时库所集)):
            当前库所 = 临时库所集[i]
            控制库所 = 'pC-' + 当前库所
            库所集.append({"id": 控制库所, "mark": 1, "m_target": 0, "delay": 0})
            for j in range(len(库所集)):
                if 库所集[j]['id'][:库所集[j]['id'].find('-')] == 当前库所:
                    控制库所连接(库所集[j]['id'], 控制库所)


    def 控制库所连接(当前库所, 控制库所):
        for i in range(len(连接集)):
            if 连接集[i]["end"] == 当前库所:
                输入变迁 = 连接集[i]["sour"]
                连接集.append({"source": "", "target": "", "sour": 控制库所, "end": 输入变迁})
            elif 连接集[i]["sour"] == 当前库所:
                输出变迁 = 连接集[i]["end"]
                连接集.append({"source": "", "target": "", "sour": 输出变迁, "end": 控制库所})


    def 修改控制库所连接():
        待装载节点 = 机器所在节点.copy()
        待装载节点.append(装载站所在节点)
        待卸载节点 = 机器所在节点.copy()
        待卸载节点.append(卸载站所在节点)

        for 装载节点 in 待装载节点:
            装载站库所 = 'p' + 装载节点
            控制库所 = 'pC-' + 装载站库所
            place_1 = [连接 for 连接 in 连接集 if 连接['end'][:4] == 装载站库所 + '-']
            for i in place_1:
                当前库所 = i["end"]
                前置变迁 = i["sour"]
                place_2 = [连接["sour"] for 连接 in 连接集 if 连接['end'] == 前置变迁 and 连接['sour'][:2] != 'pC' and 连接["sour"][1] == 'L']
                for j in place_2:
                    前置变迁_1 = [连接["sour"] for 连接 in 连接集 if 连接['end'] == j]
                    idx = 连接集.index({"source": "", "target": "", "sour": 控制库所, "end": 前置变迁})
                    连接集[idx]['end'] = 前置变迁_1[0]
                    连接集.remove({"source": "", "target": "", "sour": 控制库所, "end": 前置变迁_1[0]})
                    连接集.remove({"source": "", "target": "", "sour": 前置变迁_1[0], "end": 控制库所})

        for 卸载节点 in 待卸载节点:
            卸载站库所 = 'p' + 卸载节点
            控制库所 = 'pC-' + 卸载站库所
            place_1 = [连接 for 连接 in 连接集 if 连接['sour'][:4] == 卸载站库所 + '-']
            for i in place_1:
                当前库所 = i["sour"]
                后置变迁 = i["end"]
                place_2 = [连接["end"] for 连接 in 连接集 if
                           连接['sour'] == 后置变迁 and 连接['end'][:2] != 'pC' and 连接["end"][1] == 'U']
                for j in place_2:
                    后置变迁_1 = [连接["end"] for 连接 in 连接集 if 连接['sour'] == j]
                    idx = 连接集.index({"source": "", "target": "", "sour": 后置变迁, "end": 控制库所})
                    连接集[idx]['sour'] = 后置变迁_1[0]
                    连接集.remove({"source": "", "target": "", "sour": 控制库所, "end": 后置变迁_1[0]})
                    连接集.remove({"source": "", "target": "", "sour": 后置变迁_1[0], "end": 控制库所})


    路网库所集 = 生成库所集()
    路网变迁集, 路网连接集 = 生成变迁集和连接集()
    子网库所集, 子网变迁集, 子网连接集 = 任务子网()

    库所集 = 路网库所集 + 子网库所集
    变迁集 = 路网变迁集 + 子网变迁集
    连接集 = 路网连接集 + 子网连接集

    增加控制库所()
    修改控制库所连接()

    前置矩阵 = 生成前置矩阵()
    后置矩阵 = 生成后置矩阵()

    C_pre = 前置矩阵
    C_post = 后置矩阵
    place_names = [库所字典["id"] for 库所字典 in 库所集]
    transition_names = [变迁字典["id"] for 变迁字典 in 变迁集]
    m_0 = 获取m_0()
    m_target = 获取m_target()
    delay = 获取delay()

    def init_potential_road(target_place, places, links, delays=delay):
        e = 0
        potential_list = [0]*len(places)
        cur_place = target_place
        path_record = cur_place + ','
        search_front_road(e, potential_list, cur_place, target_place, places, links, delays, path_record)
        return potential_list

    def search_front_road(e, potential_list, cur_place, target_place, places, links, delays, path_record):
        front_transitions = [link["sour"] for link in links if link['end'] == cur_place]
        for front_transition in front_transitions:
            front_places = [link["sour"] for link in links if link['end'] == front_transition]
            for front_place in front_places:
                if front_place != target_place:
                    idx = places.index(front_place)
                    e += delays[idx]
                    if e > potential_list[idx] and path_record.find(front_place + ',') == -1:
                        path_record += front_place + ','
                        potential_list[idx] = e
                        cur_place = front_place
                        search_front_road(e, potential_list, cur_place, target_place, places, links, delays, path_record)

    def init_potential_task(target_place, places, links, potential_list, delays=delay):
        e = 0
        cur_place = target_place
        path_record = cur_place + ','
        search_front_task(e, potential_list, cur_place, target_place, places, links, delays, path_record)
        return potential_list

    def search_front_task(e, potential_list, cur_place, target_place, places, links, delays, path_record):
        front_transitions = [link["sour"] for link in links if link['end'] == cur_place]
        for front_transition in front_transitions:
            front_places = [link["sour"] for link in links if link['end'] == front_transition]
            for front_place in front_places:
                if front_place != target_place and front_place[:2] != 'pC' and front_place.find('-') != -1:
                    idx = places.index(front_place)
                    e += delays[idx]
                    if e > potential_list[idx] and path_record.find(front_place + ',') == -1:
                        path_record += front_place + ','
                        potential_list[idx] = e
                        cur_place = front_place
                        search_front_task(e, potential_list, cur_place, target_place, places, links, delays, path_record)

    if apf:
        np.savetxt('./data/agv_fms/apf/delay.txt', delay, fmt='%d')

        resources_place = [i for (i, x) in enumerate(place_names) if x[:4] == 'pss0' or x[:2] == 'pf' or x[:2] == 'pO' or x[:2] == 'pb']
        np.savetxt('./data/agv_fms/apf/resources_place.txt', resources_place, fmt='%d')

        装载站库所 = 'p' + 装载站所在节点
        路网库所名称 = [库所字典["id"] for 库所字典 in 路网库所集]
        potential_list = init_potential_road(装载站库所, 路网库所名称, 路网连接集)
        np.savetxt('./data/agv_fms/apf/apf_{}.txt'.format(装载站库所), potential_list, fmt='%d')
        for 机器节点 in 机器所在节点:
            机器库所 = 'p' + 机器节点
            potential_list = init_potential_road(机器库所, 路网库所名称, 路网连接集)
            np.savetxt('./data/agv_fms/apf/apf_{}.txt'.format(机器库所), potential_list, fmt='%d')

        potential_list = [0] * len(place_names)
        for i in range(len(工序描述)):
            基准库所 = 'pss5-' + str(i)
            potential_list = init_potential_task(基准库所, place_names, 连接集, potential_list)
        np.savetxt('./data/agv_fms/apf/apf_task.txt', potential_list[place_names.index('pss0-0'):], fmt='%d')
        n_pf_all = []
        m_idx_all = []
        for i in range(len(工序描述)):
            入站库所 = []
            资源库所 = []
            入站库所.append('pss0-' + str(i))
            资源库所.append('pss0-' + str(i))
            for j in 工序描述[i]:
                入站库所.append('pb{}-{}'.format(j+1, i))
                资源库所.append('pf{}-{}'.format(j+1, i))
                资源库所.append('pO{}-{}'.format(j+1, i))
                资源库所.append('pb{}-{}'.format(j+1, i))

            T_max = potential_list[place_names.index(入站库所[0])] - potential_list[place_names.index(入站库所[-1])]
            n_pf_line = []
            m_idx_line = []
            for pf in 入站库所:
                n_pf = []
                m_idx = []
                E_pf = potential_list[place_names.index(pf)]
                for p in 资源库所[:资源库所.index(pf)]:
                    E_p = potential_list[place_names.index(p)]
                    n_pf.append(round((T_max / (E_p - E_pf)), 3))
                    m_idx.append(place_names.index(p))
                n_pf.append(round((T_max / 0.1), 3))
                m_idx.append(place_names.index(pf))
                n_pf_line.append(n_pf)
                m_idx_line.append(m_idx)
            n_pf_all.append(n_pf_line)
            m_idx_all.append(m_idx_line)
        np.save('./data/agv_fms/apf/n_pf_all.npy', n_pf_all)
        np.save('./data/agv_fms/apf/m_idx_all.npy', m_idx_all)

    return C_pre, C_post, place_names, m_0, m_target, delay, transition_names


def generate_pn_from_json(
        path,
        apf=False
    ):
    with open(path, encoding='utf-8') as f:
        agv_fms_json = json.load(f)
    return generate_pn(
        路网节点=agv_fms_json['路网节点'],
        路网连接=agv_fms_json['路网连接'],
        工序描述=agv_fms_json['工序描述'],
        装载站所在节点=agv_fms_json['装载站所在节点'],
        卸载站所在节点=agv_fms_json['卸载站所在节点'],
        机器所在节点=agv_fms_json['机器所在节点'],
        AGV所在初始节点=agv_fms_json['AGV所在初始节点'],
        订单个数=agv_fms_json['订单个数'],
        机器加工时间=agv_fms_json['机器加工时间'],
        装卸载时间=agv_fms_json['装卸载时间'],
        apf=apf
    )


if __name__ == '__main__':
    C_pre, C_post, place_names, m_0, m_target, delay, transition_names = generate_pn_from_json("./data/agv_fms/1.json")
    print(m_0)


