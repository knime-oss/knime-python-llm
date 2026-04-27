# -*- coding: utf-8 -*-
# ------------------------------------------------------------------------
#  Copyright by KNIME AG, Zurich, Switzerland
#  Website: http://www.knime.com; Email: contact@knime.com
#
#  This program is free software; you can redistribute it and/or modify
#  it under the terms of the GNU General Public License, Version 3, as
#  published by the Free Software Foundation.
#
#  This program is distributed in the hope that it will be useful, but
#  WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program; if not, see <http://www.gnu.org/licenses>.
#
#  Additional permission under GNU GPL version 3 section 7:
#
#  KNIME interoperates with ECLIPSE solely via ECLIPSE's plug-in APIs.
#  Hence, KNIME and ECLIPSE are both independent programs and are not
#  derived from each other. Should, however, the interpretation of the
#  GNU GPL Version 3 ("License") under any applicable laws result in
#  KNIME and ECLIPSE being a combined program, KNIME AG herewith grants
#  you the additional permission to use and propagate KNIME together with
#  ECLIPSE with only the license terms in place for ECLIPSE applying to
#  ECLIPSE and the GNU GPL Version 3 applying for KNIME, provided the
#  license terms of ECLIPSE themselves allow for the respective use and
#  propagation of ECLIPSE together with KNIME.
#
#  Additional permission relating to nodes for KNIME that extend the Node
#  Extension (and in particular that are based on subclasses of NodeModel,
#  NodeDialog, and NodeView) and that only interoperate with KNIME through
#  standard APIs ("Nodes"):
#  Nodes are deemed to be separate and independent programs and to not be
#  covered works.  Notwithstanding anything to the contrary in the
#  License, the License does not apply to Nodes, you are not required to
#  license Nodes under the License, and you are granted a license to
#  prepare and propagate Nodes, in each case even if such Nodes are
#  propagated with or for interoperation with KNIME.  The owner of a Node
#  may freely choose the license terms applicable to such Node, including
#  when such Node is propagated with or for interoperation with KNIME.
# ------------------------------------------------------------------------

import util
from langchain_core.embeddings import Embeddings


class BatchedMistralAIEmbeddings(Embeddings):
    """Wraps MistralAIEmbeddings to split large inputs into batches.

    Necessary because the Mistral API rejects requests with more than 256 inputs.
    """

    def __init__(self, embeddings, batch_size: int, num_concurrent_requests: int):
        self._embeddings = embeddings
        self._batch_size = batch_size
        self._num_concurrent_requests = num_concurrent_requests

    def embed_documents(self, texts: list) -> list:
        return util.batched_apply(
            self._embeddings.embed_documents, texts, self._batch_size
        )

    async def aembed_documents(self, texts: list) -> list:
        return await util.concurrent_abatched_apply(
            self._embeddings.aembed_documents,
            texts,
            self._batch_size,
            self._num_concurrent_requests,
        )

    def embed_query(self, text: str) -> list:
        return self._embeddings.embed_query(text)

    async def aembed_query(self, text: str) -> list:
        return await self._embeddings.aembed_query(text)
